"""ICON-EU native GRIB2 -> regional numerical snow forecast (DWD v1).

Only the 00/06/12/18 UTC 120h runs are used. Six-hourly inputs match
ECMWF/GFS's temporal sampling; all output intervals stay inside +120h.
Native triangles are linearly interpolated to a regional intermediate grid;
then the shared DEM snow physics are applied. The reduced regional fields
are cached once per run/lead and shared by both base areas.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
import os
from zipfile import BadZipFile
import numpy as np
from scipy.spatial import Delaunay
from scipy.interpolate import RegularGridInterpolator

BASE = 'https://opendata.dwd.de/weather/nwp/v1/m/icon-eu'
MAX_LEAD = 120
STEP_HOURS = 6
FIELDS = ('TOT_PREC', 'SNOWLMT', 'T_2M', 'RELHUM_2M')
STATIC = ('CLAT', 'CLON', 'HSURF')
# One grid with enough padding for both DEM domains, not all of Europe.
BOUNDS = (1.5, 17.7, 42.7, 54.7)
STEP = 0.04
CACHE_VERSION = 'v1'


def field_url(run, lead, parameter):
    par = parameter.upper()
    stamp = quote(run.strftime('%Y-%m-%dT%H:00'), safe='-T')
    return (f'{BASE}/p/{par}/r/{stamp}/s/PT{int(lead):03d}H00M.grib2',
            f'icon-eu-native_{run:%Y%m%d%H}_{int(lead):03d}_{par}.grib2')


def day_windows(run, now, days=5):
    """Same UTC-day convention as ECMWF/GFS; last day can be truncated."""
    if not 1 <= days <= 5:
        raise ValueError('ICON-EU supports 1..5 calendar days')
    first = max(0, int((now-run).total_seconds()//3600))
    start = first - first % STEP_HOURS
    windows = []
    while len(windows) < days and start < MAX_LEAD:
        end = min(MAX_LEAD, start + 24 - (run+timedelta(hours=start)).hour)
        if end <= start or start % STEP_HOURS or end % STEP_HOURS:
            raise ValueError('ICON-EU forecast windows must align to six-hour leads')
        windows.append((start, end))
        start = end
    if not windows:
        raise ValueError('ICON-EU run has expired')
    return windows


def newest_run(session, max_age_h=24, now=None, exists=None):
    if exists is None:
        from dwd_icon_native import exists
    now = now or datetime.now(timezone.utc)
    latest = now.replace(hour=now.hour//6*6, minute=0, second=0, microsecond=0)
    for back in range(int(max_age_h//6)+2):
        run = latest-timedelta(hours=6*back)
        if (now-run).total_seconds() > max_age_h*3600:
            break
        # Check the horizon before static inputs, not a short intermediate run.
        required = [(p,120) for p in FIELDS] + [(p,0) for p in STATIC]
        for par, lead in required:
            if not exists(session, field_url(run,lead,par)[0]):
                print(f'ICON-EU {run:%d/%m %H}z incomplete: {par} +{lead}', flush=True)
                break
        else:
            print(f'ICON-EU v1 run: {run:%Y-%m-%d %H} UTC (+120 h)',flush=True)
            return run
    raise RuntimeError('No complete recent 120h ICON-EU run')


def wet_bulb(t_c, rh):
    rh=np.clip(rh,1.,100.)
    return (t_c*np.arctan(.151977*np.sqrt(rh+8.313659)) + np.arctan(t_c+rh)
            - np.arctan(rh-1.676331) + .00391838*rh**1.5*np.arctan(.023101*rh)-4.686035)


def snowline(limit, temp_k, rh, orog, snow_tw=1.3, lapse=.005):
    # Same missing-SNOWLMT fallback as the existing ICON-D2 physics.
    valid=np.isfinite(limit)&(limit>=-100)&(limit<=8000)
    return np.where(valid,limit,orog+(wet_bulb(temp_k-273.15,rh)-snow_tw)/lapse)


class NativeSubset:
    """Linear triangle interpolation with precomputed native-cell weights."""
    def __init__(self, lon, lat, uuid=None, bounds=BOUNDS, step=STEP):
        lon,lat=np.asarray(lon),np.asarray(lat)
        if lon.ndim!=1 or lon.shape!=lat.shape or not np.isfinite(lon).all() or not np.isfinite(lat).all():
            raise ValueError('Invalid ICON-EU native geometry')
        self.size,self.uuid=lon.size,uuid
        w,e,s,n=bounds
        self.x=np.linspace(w,e,int(round((e-w)/step))+1)
        self.y=np.linspace(s,n,int(round((n-s)/step))+1)
        scale=np.cos(np.deg2rad((s+n)/2))
        selected=np.flatnonzero((lon>=w-.4)&(lon<=e+.4)&(lat>=s-.4)&(lat<=n+.4))
        if len(selected)<4: raise ValueError('No native ICON-EU cells covering requested region')
        self.selected=selected
        pts=np.column_stack((lon[selected]*scale,lat[selected]))
        tri=Delaunay(pts)
        xx,yy=np.meshgrid(self.x,self.y)
        targets=np.column_stack((xx.ravel()*scale,yy.ravel()))
        simplex=tri.find_simplex(targets)
        if np.any(simplex<0): raise ValueError('ICON-EU subset outside native grid')
        delta=targets-tri.transform[simplex,2,:]
        bary=np.einsum('nij,nj->ni',tri.transform[simplex,:2,:],delta)
        self.weights=np.column_stack((bary,1-bary.sum(axis=1)))
        self.indices=tri.simplices[simplex]
        self.shape=xx.shape

    def subset(self, values, uuid=None):
        values=np.asarray(values)
        if values.shape!=(self.size,) or (uuid is not None and self.uuid is not None and uuid!=self.uuid):
            raise ValueError('ICON-EU native grid mismatch')
        return values[self.selected]

    def interpolate(self, regional_values):
        z=np.sum(regional_values[self.indices]*self.weights,axis=1).reshape(self.shape)
        if not np.isfinite(z).all(): raise ValueError('Invalid regional ICON-EU field')
        return z.astype(np.float32)


class RegionalFields:
    def __init__(self, folder, session, run):
        self.folder=Path(folder); self.folder.mkdir(parents=True,exist_ok=True)
        self.session,self.run=session,run
        self.geometry=None; self.orog=None; self.memory={}

    def _native(self, par, lead):
        from dwd_icon_native import download, decode
        url,name=field_url(self.run,lead,par)
        path=download(self.session,self.folder,url,name)
        return decode(path),path

    def _geometry(self):
        if self.geometry is None:
            from dwd_icon_native import coordinates_degrees
            (lat,lu,lid),_=self._native('CLAT',0)
            (lon,ou,oid),_=self._native('CLON',0)
            if 'rad' in lu.lower() or ('deg' not in lu.lower() and np.max(np.abs(lat))<=np.pi/2):
                if 'deg' not in ou.lower() and 'rad' not in ou.lower(): ou='rad'
            lat=coordinates_degrees(lat,lu,latitude=True); lon=coordinates_degrees(lon,ou)
            if lid is not None and oid is not None and lid!=oid: raise ValueError('ICON-EU coordinate UUID mismatch')
            self.geometry=NativeSubset(lon,lat,lid or oid)
            (orog,_,uid),_=self._native('HSURF',0)
            self.orog=self.geometry.subset(orog,uid)
            if not np.isfinite(self.orog).all(): raise ValueError('Invalid ICON-EU HSURF')
            print(f'ICON-EU native: {lon.size:,} cells; {len(self.orog):,} regional cells; {self.geometry.shape} intermediate grid',flush=True)
        return self.geometry

    def get(self,lead):
        if lead in self.memory: return self.memory[lead]
        path=self.folder/f'icon-eu-subset_{self.run:%Y%m%d%H}_{lead:03d}_{CACHE_VERSION}.npz'
        keys=('x','y','tp','limit','temp','orog')
        w,e,s,n=BOUNDS
        expected_x=np.linspace(w,e,int(round((e-w)/STEP))+1)
        expected_y=np.linspace(s,n,int(round((n-s)/STEP))+1)
        try:
            with np.load(path,allow_pickle=False) as f: fields={k:f[k] for k in keys}
            if not (np.array_equal(fields['x'],expected_x) and np.array_equal(fields['y'],expected_y)):
                raise ValueError('Regional grid changed')
            if any(fields[k].shape!=(expected_y.size,expected_x.size) or not np.isfinite(fields[k]).all() for k in keys[2:]):
                raise ValueError('Invalid cached field')
            os.utime(path,None)
            print(f'DATA CACHE HIT: {path.name}',flush=True)
        except (OSError,ValueError,KeyError,EOFError,BadZipFile):
            path.unlink(missing_ok=True)
            geom=self._geometry(); raw={}; paths=[]
            for par in FIELDS:
                (values,unit,uid),source=self._native(par,lead)
                raw[par]=geom.subset(values,uid); paths.append(source)
                if par=='TOT_PREC' and unit.strip().lower() in ('m','metre','meter'):
                    raw[par]*=1000.
                if par=='RELHUM_2M' and unit.strip() in ('1','fraction','(0 - 1)'):
                    raw[par]*=100.
            if not all(np.isfinite(raw[p]).all() for p in ('TOT_PREC','T_2M','RELHUM_2M')):
                raise ValueError(f'Missing ICON-EU meteorological field +{lead}h')
            if np.min(raw['TOT_PREC']) < -.1 or np.min(raw['T_2M'])<180 or np.max(raw['T_2M'])>340:
                raise ValueError(f'Unexpected ICON-EU precipitation/temperature units +{lead}h')
            line=snowline(raw['SNOWLMT'],raw['T_2M'],raw['RELHUM_2M'],self.orog)
            fields={'x':geom.x,'y':geom.y,'tp':geom.interpolate(np.maximum(raw['TOT_PREC'],0.)),
                    'limit':geom.interpolate(line),'temp':geom.interpolate(raw['T_2M']-273.15),
                    'orog':geom.interpolate(self.orog)}
            tmp=path.with_suffix('.writing.npz')
            try:
                np.savez_compressed(tmp,**fields); tmp.replace(path)
            finally: tmp.unlink(missing_ok=True)
            # Retain the compact decoded fields, not redundant full-Europe GRIBs.
            for source in paths: source.unlink(missing_ok=True)
        self.memory[lead]=fields
        return fields


def iterate_steps(mod, session, run, steps, area, include_ground_temp=False):
    """Same DEM correction, transition band and density as the other models."""
    if len(steps)<2 or steps[0]<0 or steps[-1]>MAX_LEAD or any(b-a!=STEP_HOURS for a,b in zip(steps,steps[1:])):
        raise ValueError('Invalid ICON-EU lead sequence')
    source=getattr(mod,'_icon_eu_fields',None)
    if source is None or source.run!=run:
        source=mod._icon_eu_fields=RegionalFields(mod.DATA_DIR,session,run)
    extent=mod.AREA_LIMITS[area]; resolution=mod.GRID_STEP[area]
    xf,yf,dem=mod.load_dem(session,extent,resolution,mod.DEM_ZOOM[area])
    land=np.isfinite(dem); dem0=np.where(land,dem,0.)
    factor=mod.precip_factor(dem,resolution)
    xx,yy=np.meshgrid(xf,yf); targets=np.column_stack((yy.ravel(),xx.ravel()))
    def fine(field, f):
        return RegularGridInterpolator((f['y'],f['x']),field,method='linear',bounds_error=True)(targets).reshape(dem.shape)
    prev=None
    for lead in steps:
        f=source.get(lead)
        if prev is not None:
            delta=f['tp']-prev['tp']
            if np.min(delta)<-0.5: raise ValueError(f'ICON-EU run-total precipitation decreased at +{lead}h')
            precip=np.maximum(fine(np.maximum(delta,0.),f),0.)*factor
            line=fine(.5*(f['limit']+prev['limit']),f)
            frac=np.clip((dem0-(line-mod.SNOW_BAND_M))/(2*mod.SNOW_BAND_M),0.,1.)
            snow_mm=np.where(land,precip*frac,0.)
            rain_mm=np.where(land,precip-snow_mm,0.)
            density=mod.snow_cm_per_mm(dem0,line) if mod.VARIABLE_DENSITY else mod.SNOW_CM_PER_MM
            temp=(fine(.5*(f['temp']+prev['temp']),f)-.0065*(dem0-fine(f['orog'],f))) if include_ground_temp else None
            yield {'a':lead-STEP_HOURS,'b':lead,'xf':xf,'yf':yf,'land':land,
                   'snow_mm':snow_mm,'rain_mm':rain_mm,'snow_cm':snow_mm*density,'temp':temp}
        prev=f


def configure(mod):
    mod.MODEL_LABEL='ICON-EU'; mod.FILE_PREFIX='icon_eu'
    mod.RUN_HOURS=(0,6,12,18); mod.STEP_HOURS=STEP_HOURS; mod.N_DAYS=5
    mod.PRECIP_SMOOTH_DEG=.10
    mod.newest_run=lambda session,last_lead: newest_run(session,mod.MAX_RUN_AGE_H)
    mod.day_windows=lambda run,now: day_windows(run,now,mod.N_DAYS)
    mod.iterate_steps=lambda session,run,steps,area,include_ground_temp=True: iterate_steps(mod,session,run,steps,area,include_ground_temp)
