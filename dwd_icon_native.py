"""DWD ICON-D2 v1 feed (plain GRIB2, native triangular cell centres).

Remap once per grid to a 0.02-degree regular grid using nearest cells in
locally metric coordinates. This preserves undefined snow limits and avoids
interpolating missing values into valid cells. The existing downstream model
interpolation/downscaling is unchanged. No data outside the native domain are
intentionally extrapolated; points beyond one typical cell spacing are masked.
"""
from pathlib import Path
from urllib.parse import quote
from datetime import timedelta, datetime, timezone
import os
import time
import numpy as np
from scipy.spatial import cKDTree
import eccodes
import requests

BASE = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-d2'
STEP = 0.02


def field_url(run, lead, parameter, level=None):
    par = parameter.upper()
    level_path = '' if level is None else f'/lvt1/100/lv1/{int(level)*100}'
    stamp = quote(run.strftime('%Y-%m-%dT%H:00'), safe='-T')
    url = f'{BASE}/p/{par}{level_path}/r/{stamp}/s/PT{int(lead):03d}H00M.grib2'
    name = f'icon-d2-native_{run:%Y%m%d%H}_{int(lead):03d}_{par}'
    if level is not None:
        name += f'_{int(level)}hPa'
    return url, name + '.grib2'


def exists(session, url):
    for attempt in range(3):
        try:
            with session.head(url, timeout=12, allow_redirects=True) as r:
                if r.status_code == 200:
                    return True
                if r.status_code in (404, 410):
                    return False
                if r.status_code not in (403, 405):
                    r.raise_for_status()
                else:
                    with session.get(url, timeout=20, stream=True) as rr:
                        if rr.status_code in (404, 410):
                            return False
                        rr.raise_for_status()
                        return True
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f'Could not check DWD availability: {url}')


def valid_grib(path):
    try:
        with path.open('rb') as f:
            if f.read(4) != b'GRIB':
                return False
            f.seek(-4, os.SEEK_END)
            return f.read() == b'7777'
    except (OSError, ValueError):
        return False


def download(session, folder, url, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / name
    if valid_grib(out):
        os.utime(out,None)
        print(f"DATA CACHE HIT: {out.name}",flush=True)
        return out
    part = out.with_suffix('.part')
    for attempt in range(3):
        try:
            with session.get(url, timeout=(15,120), stream=True) as r:
                r.raise_for_status()
                with part.open('wb') as f:
                    for chunk in r.iter_content(1024*1024):
                        if chunk:
                            f.write(chunk)
            if not valid_grib(part):
                raise ValueError(f'Incomplete or non-GRIB DWD file: {url}')
            part.replace(out)
            return out
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            part.unlink(missing_ok=True)


def _key(gid, key, default=None):
    try:
        return eccodes.codes_get(gid, key)
    except Exception:
        return default


def decode(path):
    """Return values, units and optional native grid identifier."""
    with Path(path).open('rb') as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            raise ValueError(f'Empty GRIB: {path}')
        try:
            z = np.asarray(eccodes.codes_get_values(gid), dtype=float)
            if _key(gid, 'bitmapPresent', 0):
                z[z == _key(gid, 'missingValue', 9999)] = np.nan
            unit = str(_key(gid, 'units', ''))
            uuid = _key(gid, 'uuidOfHGrid')
            if isinstance(uuid, (list, np.ndarray)):
                uuid = tuple(uuid)
            if uuid in ('', '00000000000000000000000000000000', 'MISSING'):
                uuid = None
        finally:
            eccodes.codes_release(gid)
        extra = eccodes.codes_grib_new_from_file(f)
        if extra is not None:
            eccodes.codes_release(extra)
            raise ValueError(f'Expected one field per v1 file: {path}')
    return z, unit, uuid


def coordinates_degrees(a, units, latitude=False):
    a = np.asarray(a, dtype=float)
    units = units.lower()
    # DWD CLAT/CLON can be in radians, depending on GRIB table version.
    if 'rad' in units:
        a = np.rad2deg(a)
    elif 'deg' not in units and latitude and np.nanmax(np.abs(a)) <= np.pi/2:
        a = np.rad2deg(a)
    if not np.isfinite(a).all():
        raise ValueError('Missing native ICON coordinate')
    return a if latitude else (a+180) % 360 - 180


class NativeGrid:
    def __init__(self, lon, lat, uuid=None):
        if lon.shape != lat.shape or lon.ndim != 1 or lon.size < 4:
            raise ValueError('Invalid native ICON coordinates')
        self.size, self.uuid = lon.size, uuid
        if not (np.min(lat) > 25 and np.max(lat) < 75 and np.min(lon) > -30 and np.max(lon) < 50):
            raise ValueError('ICON-D2 coordinates outside expected European domain')
        self.x = np.round(np.arange(np.ceil(lon.min()/STEP)*STEP, np.floor(lon.max()/STEP)*STEP+STEP/2, STEP), 4)
        self.y = np.round(np.arange(np.ceil(lat.min()/STEP)*STEP, np.floor(lat.max()/STEP)*STEP+STEP/2, STEP), 4)
        scale = np.cos(np.deg2rad(float(np.median(lat))))
        points = np.column_stack((lon*scale, lat))
        tree = cKDTree(points)
        sample = points[::max(1,len(points)//10000)]
        spacing = float(np.median(tree.query(sample, k=2)[0][:,1]))
        xx, yy = np.meshgrid(self.x, self.y)
        dist, idx = tree.query(np.column_stack((xx.ravel()*scale, yy.ravel())), workers=2)
        self.indices = idx.reshape(xx.shape)
        self.valid = dist.reshape(xx.shape) <= spacing * 1.10
        print(f'ICON-D2 native: {self.size:,} cells -> {self.x.size}x{self.y.size} regular; {self.valid.sum():,} covered', flush=True)

    def remap(self, values, uuid=None, box=None):
        if values.size != self.size or (uuid is not None and self.uuid is not None and uuid != self.uuid):
            raise ValueError('ICON-D2 native grid mismatch')
        z = np.where(self.valid, values[self.indices], np.nan)
        if box is None:
            return self.x, self.y, z
        w,e,s,n = box
        ix = (self.x>=w)&(self.x<=e)
        iy = (self.y>=s)&(self.y<=n)
        return self.x[ix], self.y[iy], z[np.ix_(iy,ix)]


# One cached mapping per selected run, shared by the two consumers within a process.
_GRIDS = {}


def grid_for(session, folder, run):
    key = (str(Path(folder).resolve()), run)
    if key not in _GRIDS:
        coords = []
        for par in ('CLAT','CLON'):
            url, name = field_url(run, 0, par)
            coords.append(decode(download(session, folder, url, name)))
        (lat, lu, lid), (lon, ou, oid) = coords
        # If units are unknown and latitude is radian-scale, longitude is too.
        if 'rad' in lu.lower() or ('deg' not in lu.lower() and np.nanmax(np.abs(lat)) <= np.pi/2):
            if 'deg' not in ou.lower() and 'rad' not in ou.lower():
                ou = 'rad'
        lat = coordinates_degrees(lat, lu, latitude=True)
        lon = coordinates_degrees(lon, ou)
        if lid is not None and oid is not None and lid != oid:
            raise ValueError('CLAT/CLON native grids differ')
        _GRIDS[key] = NativeGrid(lon, lat, lid or oid)
    return _GRIDS[key]


def read_path(session, folder, run, path, box=None):
    grid = grid_for(session, folder, run)
    z, unit, uuid = decode(path)
    return (*grid.remap(z, uuid, box), unit)


def load(session, folder, run, lead, par, box=None, optional=False, level=None):
    url, name = field_url(run, lead, par, level)
    path = Path(folder) / name
    if optional and not valid_grib(path) and not exists(session, url):
        return None
    return read_path(session, folder, run, download(session, folder, url, name), box)


def newest_run(session, required, max_age_h=24):
    """Find latest coherent run; check static grid plus endpoint fields."""
    now = datetime.now(timezone.utc)
    last = now.replace(hour=now.hour//3*3, minute=0,second=0,microsecond=0)
    req = list(required) + [(p,0) for p in ('CLAT','CLON','HSURF')]
    for back in range(int(max_age_h//3)+2):
        run = last-timedelta(hours=3*back)
        if (now-run).total_seconds()>max_age_h*3600:
            break
        for par, lead in req:
            if not exists(session, field_url(run,lead,par)[0]):
                print(f'ICON-D2 {run:%d/%m %H}z incomplete: {par} +{lead}', flush=True)
                break
        else:
            print(f'ICON-D2 v1 run: {run:%Y-%m-%d %H} UTC', flush=True)
            return run
    raise RuntimeError('No complete recent ICON-D2 v1 run (check DWD field URLs in log)')
