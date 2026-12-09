#!/usr/bin/env python3
"""Alpine snow-depth anomalies for the same calendar day in 2021-2026.

Historical fields and the 1991-2020 reference are S3M-Alps HS. The 2026
field is ICON-D2 H_SNOW, acquired using the repository's native-grid reader.
All depth calculations use metres. The mixed-model 2026 result is provisional.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import traceback
from urllib.parse import quote

import numpy as np
import requests
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject

STAC_URL = 'https://stac.eurac.edu/'
COLLECTION = 'S3M-Alps_HS'
BUCKET = 'https://eurac-eo.s3-eu-west-1.amazonaws.com/'
WEST, EAST, SOUTH, NORTH, RES = 5.0, 17.25, 43.65, 48.85, 0.025
WIDTH = round((EAST - WEST) / RES)
HEIGHT = round((NORTH - SOUTH) / RES)
TRANSFORM = from_origin(WEST, NORTH, RES, RES)
SHAPE = (HEIGHT, WIDTH)
LOG = logging.getLogger('alps-snow')
CITIES = [('Geneve',6.145,46.205),('Chamonix',6.869,45.924),
          ('Zermatt',7.749,46.021),('Zurich',8.54,47.38),
          ('Davos',9.84,46.80),('St. Moritz',9.84,46.50),
          ('Innsbruck',11.39,47.26),('Bolzano',11.36,46.50),
          ('Salzburg',13.05,47.80),('Grenoble',5.73,45.19)]


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                     default=str), encoding='utf-8')


def session_with_retry():
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    s.mount('https://', HTTPAdapter(max_retries=Retry(
        total=3, connect=3, read=2, backoff_factor=1.0,
        status_forcelist=(429,500,502,503,504), allowed_methods=('GET','HEAD'))))
    return s


class S3MResolver:
    """Read-only public catalog and object-store discovery. No guessed date keys."""
    def __init__(self):
        self.session = session_with_retry()
        self.collection = {}
        self.index = None
        self.index_error = None
        self.template = None
        self.template_checked = False
        self.routes = ['collection', 'search']
        self.session.headers.update({'User-Agent': 'Alpine-snow-research/3.0',
                                     'Accept': 'application/json, */*'})
        try:
            self.collection = self.get_json(STAC_URL + 'collections/' + COLLECTION)
        except Exception as exc:
            LOG.warning('STAC collection metadata unavailable: %s', exc)

    def get_json(self, url, params=None):
        r = self.session.get(url, params=params, timeout=(10, 30))
        if not r.ok:
            raise RuntimeError(f'HTTP {r.status_code} {r.url}: {r.text[:350]}')
        return r.json()

    def features(self, route, day=None):
        params = {'limit': 5 if day else 20}
        if route == 'collection':
            url = STAC_URL + 'collections/' + COLLECTION + '/items'
        else:
            url = STAC_URL + 'search'
            params['collections'] = COLLECTION
        if day is not None:
            params['datetime'] = f'{day}T00:00:00Z/{day}T23:59:59.999Z'
        data = self.get_json(url, params)
        items = data.get('features')
        if not isinstance(items, list):
            raise RuntimeError(f'{route}: no FeatureCollection features; keys={list(data)}')
        return items

    @staticmethod
    def item_date(item):
        p = item.get('properties', {})
        stamp = p.get('datetime') or p.get('start_datetime')
        try:
            return date.fromisoformat(str(stamp)[:10])
        except ValueError:
            return None

    @staticmethod
    def item_result(item):
        from urllib.parse import urljoin
        assets = item.get('assets', {})
        asset = assets.get(COLLECTION)
        if asset is None:
            tifs = [a for a in assets.values() if '.tif' in a.get('href','').lower()]
            if len(tifs) != 1:
                raise RuntimeError(f'Ambiguous S3M assets: {list(assets)}')
            asset = tifs[0]
        item_id = str(item['id'])
        href = asset.get('href', '')
        if href.startswith('s3://eurac-eo/'):
            href = BUCKET + href[len('s3://eurac-eo/'):]
        elif href and '://' not in href:
            self_link = next((x['href'] for x in item.get('links', [])
                              if x.get('rel') == 'self' and x.get('href')), '')
            href = urljoin(self_link, href) if self_link else ''
        canonical = BUCKET + COLLECTION + '/' + quote(item_id, safe='') + '.tif'
        urls = list(dict.fromkeys(u for u in (href, canonical) if u.startswith('https://')))
        return item_id, urls, asset, item.get('properties', {})

    @staticmethod
    def dates_in_key(key):
        import re
        found = set()
        for m in re.finditer(r'(?<!\d)((?:19|20)\d{2})[-_/]?([01]\d)[-_/]?([0-3]\d)(?!\d)', key):
            try:
                found.add(date(*map(int, m.groups())))
            except ValueError:
                pass
        return found

    def build_index(self):
        """List public S3 object keys, with full pagination; do this at most once."""
        from xml.etree import ElementTree as ET
        self.index = {}
        samples = []
        token = None
        seen = set()
        count = 0
        try:
            while True:
                params = {'list-type': '2', 'prefix': COLLECTION + '/', 'max-keys': '1000'}
                if token:
                    params['continuation-token'] = token
                r = self.session.get(BUCKET, params=params, timeout=(10, 45))
                if not r.ok:
                    raise RuntimeError(f'S3 list HTTP {r.status_code}: {r.text[:500]}')
                root = ET.fromstring(r.content)
                if root.tag.split('}')[-1] != 'ListBucketResult':
                    raise RuntimeError(f'Unexpected S3 list response: {root.tag}')
                for node in root.findall('./{*}Contents/{*}Key'):
                    key = node.text or ''
                    if not key.startswith(COLLECTION + '/') or not key.lower().endswith(('.tif','.tiff')):
                        continue
                    count += 1
                    if len(samples) < 5:
                        samples.append(key)
                    dates = self.dates_in_key(key)
                    if len(dates) == 1:
                        self.index.setdefault(next(iter(dates)), []).append(key)
                if (root.findtext('./{*}IsTruncated') or '').lower() != 'true':
                    break
                token = root.findtext('./{*}NextContinuationToken')
                if not token or token in seen:
                    raise RuntimeError('Invalid S3 pagination token')
                seen.add(token)
                if len(seen) > 100:
                    raise RuntimeError('S3 catalog exceeds 100 pages; aborting')
            LOG.info('S3M S3 index: %d TIFF objects, %d recognizable dates; sample keys: %s',
                     count, len(self.index), samples)
            if not self.index:
                raise RuntimeError(f'No recognizable dated S3M TIFF keys; sample keys: {samples}')
        except Exception as exc:
            self.index = {}
            self.index_error = str(exc)
            LOG.warning('Public S3 listing unavailable: %s', exc)

    def discover_template(self):
        """Infer a key pattern only from >=2 catalog items with known dates."""
        self.template_checked = True
        patterns = {}
        for route in ('collection', 'search'):
            try:
                items = self.features(route)
            except Exception as exc:
                LOG.warning('STAC unfiltered %s failed: %s', route, exc)
                continue
            LOG.info('STAC unfiltered %s sample IDs: %s', route,
                     [i.get('id') for i in items[:5]])
            for item in items:
                day = self.item_date(item)
                if day is None:
                    continue
                item_id = str(item.get('id', ''))
                for fmt in ('%Y-%m-%d','%Y%m%d','%Y_%m_%d'):
                    stamp = day.strftime(fmt)
                    if item_id.count(stamp) != 1:
                        continue
                    pre, post = item_id.split(stamp)
                    patterns.setdefault((pre,post,fmt),set()).add(day)
            proven = [p for p,days in patterns.items() if len(days) >= 2]
            if len(proven) == 1:
                self.template = proven[0]
                LOG.info('S3M verified item naming template: %s', self.template)
                return

    def resolve(self, day):
        errors = []
        # If a public object index is available, avoid unnecessary STAC calls.
        if self.index is not None and day in self.index:
            return self.index_result(day)
        for route in list(self.routes):
            try:
                items = self.features(route, day)
                matched = [i for i in items if self.item_date(i) == day]
                if len(matched) == 1:
                    return self.item_result(matched[0])
                if len(matched) > 1:
                    raise RuntimeError(f'Ambiguous STAC date {day}: {[i.get("id") for i in matched]}')
                errors.append(f'STAC {route}: {len(items)} items, none dated {day}')
            except Exception as exc:
                errors.append(f'STAC {route}: {exc}')
        if self.index is None:
            self.build_index()
        if day in self.index:
            return self.index_result(day)
        errors.append(f'S3 listing: {self.index_error or "no matching dated object"}')
        # A public bucket can allow GET on objects but disallow listing.
        if not self.template_checked:
            self.discover_template()
        if self.template is not None:
            pre,post,fmt = self.template
            item_id = pre + day.strftime(fmt) + post
            url = BUCKET + COLLECTION + '/' + quote(item_id, safe='') + '.tif'
            # Verify the actual object before returning; do not presume existence.
            try:
                with self.session.get(url, headers={'Range':'bytes=0-7'},
                                      stream=True, timeout=(10,30)) as r:
                    if r.status_code not in (200,206):
                        raise RuntimeError(f'HTTP {r.status_code}: {r.text[:300]}')
                    header = r.raw.read(4)
                    if header not in (b'II*\x00',b'MM\x00*',b'II+\x00',b'MM\x00+'):
                        raise RuntimeError(f'Not a TIFF header: {header!r}')
                return item_id,[url],{}, {'datetime':f'{day}T00:00:00Z',
                                          'discovery':'catalog-derived key; TIFF header checked'}
            except Exception as exc:
                errors.append(f'S3 derived object {url}: {exc}')
        else:
            errors.append('No independently established filename template')
        raise RuntimeError(f'S3M {day}: public data discovery failed. ' + ' | '.join(errors))

    def index_result(self, day):
        keys = list(dict.fromkeys(self.index[day]))
        if len(keys) != 1:
            raise RuntimeError(f'S3M {day}: ambiguous dated S3 objects: {keys[:10]}')
        key = keys[0]
        return Path(key).stem, [BUCKET + quote(key,safe='/')], {}, {
            'datetime':f'{day}T00:00:00Z','discovery':'public S3 object listing'}


def open_catalog():
    resolver = S3MResolver()
    return resolver, resolver.collection


def find_s3m(catalog, day):
    return catalog.resolve(day)


def to_metres(unit):
    if unit is None:
        return None
    key = str(unit).strip().lower().strip('[]()')
    table = {'m':1., 'meter':1., 'metre':1., 'meters':1., 'metres':1.,
             'cm':.01, 'centimeter':.01, 'centimetre':.01,
             'centimeters':.01, 'centimetres':.01,
             'mm':.001, 'millimeter':.001, 'millimetre':.001,
             'millimeters':.001, 'millimetres':.001}
    return table.get(key)


def read_units(meta):
    """Read explicit unit fields only; never infer units from a depth range."""
    if not isinstance(meta, dict):
        return []
    found = [meta.get('unit'), meta.get('units')]
    for key in ('raster:bands', 'bands'):
        if isinstance(meta.get(key), list):
            for band in meta[key]:
                if isinstance(band, dict):
                    found += [band.get('unit'), band.get('units')]
    return [x for x in found if x is not None]


def raster_metadata(ds, extra, props, collection):
    tags = {**ds.tags(), **ds.tags(1)}
    units = [u for u in ds.units if u is not None]
    units += [v for k,v in tags.items() if k.lower() in
              ('unit','units','unittype','unit_type')]
    units += read_units(extra) + read_units(props)
    # Collection-level band metadata is a fallback, not a guessed conversion.
    collection_units = read_units(collection)
    for key in ('item_assets', 'assets'):
        assets = collection.get(key, {})
        if isinstance(assets, dict):
            collection_units += read_units(assets.get(COLLECTION, {}))
    if not any(to_metres(u) is not None for u in units):
        units += collection_units
    return {'raster_units':list(ds.units), 'unit_candidates':units,
            'band_scale':ds.scales[0], 'band_offset':ds.offsets[0],
            'nodata':ds.nodata, 'dtype':ds.dtypes[0], 'crs':str(ds.crs),
            'shape':[ds.height,ds.width], 'tags':tags,
            'asset_metadata':extra, 'item_properties':props}


class S3MUnitError(RuntimeError):
    pass


def s3m_factor(unit, metadata):
    found = {to_metres(u) for u in metadata['unit_candidates']}
    found.discard(None)
    if unit != 'auto':
        override = to_metres(unit)
        if found and found != {override}:
            raise S3MUnitError(f'Explicit --s3m-unit {unit} conflicts with '
                               f'file metadata {metadata["unit_candidates"]}.')
        return override
    if len(found) == 1:
        return found.pop()
    raise S3MUnitError('S3M unit missing or contradictory. See s3m_metadata.json '
                       'in the artifact; verify product units before choosing m/cm/mm. '
                       f'Candidates: {metadata["unit_candidates"]}')


def check_depth(a, source):
    a = np.asarray(a, dtype=np.float32).copy()
    a[~np.isfinite(a)] = np.nan
    v = a[np.isfinite(a)]
    if v.size == 0:
        raise RuntimeError(f'{source}: no valid snow-depth pixels')
    if float(v.min()) < -.05 or float(np.percentile(v,99)) > 25:
        raise RuntimeError(f'{source}: invalid depths: min={v.min():.4g} m, '
                           f'p99={np.percentile(v,99):.4g} m; check scale/nodata/unit')
    a[a < 0] = 0
    return a


def raster_grid(ds, factor):
    if ds.crs is None:
        raise RuntimeError('S3M raster CRS is missing')
    with WarpedVRT(ds, crs='EPSG:4326', transform=TRANSFORM, width=WIDTH,
                   height=HEIGHT, resampling=Resampling.average,
                   dtype='float32', nodata=np.nan) as vrt:
        a = vrt.read(1, masked=True).astype('float32').filled(np.nan)
    a = (a * ds.scales[0] + ds.offsets[0]) * factor
    return check_depth(a, 'S3M')


def with_s3m_raster(catalog, collection, day, unit, out, callback):
    """Open the COG and run callback(ds, factor); retain diagnostic metadata."""
    item, urls, extra, props = find_s3m(catalog, day)
    errors = []
    for url in urls:
        LOG.info('S3M %s: %s', day, url)
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                              GDAL_HTTP_MAX_RETRY='3', GDAL_HTTP_RETRY_DELAY='2',
                              CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.tiff'):
                with rasterio.open(url) as ds:
                    meta = raster_metadata(ds, extra, props, collection)
                    meta.update(date=str(day), item=item, url=url)
                    # A sample of stored values helps diagnose absent metadata.
                    small = ds.read(1, out_shape=(min(ds.height,128),min(ds.width,128)),
                                    masked=True).compressed()
                    small = small[np.isfinite(small)]
                    if small.size:
                        meta['raw_sample_percentiles'] = np.percentile(
                            small,[0,25,50,75,95,99,100]).tolist()
                    write_json(Path(out)/'s3m_metadata.json', meta)
                    factor = s3m_factor(unit, meta)
                    result = callback(ds, factor)
                    return result, {'date':str(day),'model':COLLECTION,'item':item,
                                    'url':url,'unit_to_m':factor,
                                    'scale':ds.scales[0],'offset':ds.offsets[0]}
        except S3MUnitError:
            raise
        except rasterio.errors.RasterioIOError as exc:
            errors.append(f'{url}: {exc}')
    raise RuntimeError(f'Unable to open S3M raster {day}: {errors}')


def load_s3m(catalog, collection, day, cache, unit, out, audit):
    # Version cache entries because unit checks and provenance changed.
    path = cache/f'S3M_v2_{day:%Y%m%d}_{unit}.npy'
    meta = path.with_suffix('.json')
    if path.exists() and meta.exists():
        a = np.load(path, allow_pickle=False)
        if a.shape == SHAPE:
            audit.append({**json.loads(meta.read_text()), 'cached':True})
            return a
    a, source = with_s3m_raster(catalog, collection, day, unit, out, raster_grid)
    np.save(path, a)
    write_json(meta, source)
    audit.append(source)
    return a


def native_icon(day, out, cache):
    """Reuse dwd_icon_native.py, already in the operational repository."""
    import dwd_icon_native as native
    # Save a reusable current-day snapshot OUTSIDE cache for the Actions artifact.
    snapshot = out/f'ICON_D2_H_SNOW_{day:%Y%m%d}.npz'
    metadata_path = snapshot.with_suffix('.json')
    if snapshot.exists() and metadata_path.exists():
        a = np.load(snapshot, allow_pickle=False)['snow_depth_m']
        if a.shape == SHAPE:
            return a, json.loads(metadata_path.read_text())
    s = session_with_retry()
    now = datetime.now(timezone.utc)
    if day > now.date():
        raise RuntimeError(f'Target day {day} is in the future')
    folder = cache/'native_grib'
    errors = []
    # Choose the latest complete +0 UTC run on exactly the target date.
    for hour in (21,18,15,12,9,6,3,0):
        run = datetime(day.year,day.month,day.day,hour,tzinfo=timezone.utc)
        if run > now:
            continue
        try:
            fields = ('H_SNOW','CLAT','CLON')
            if not all(native.exists(s,native.field_url(run,0,p)[0]) for p in fields):
                continue
            lon,lat,a,unit = native.load(s,folder,run,0,'H_SNOW',
                                         box=(WEST-.05,EAST+.05,SOUTH-.05,NORTH+.05))
            factor = to_metres(unit)
            if factor != 1.:
                raise RuntimeError(f'Unexpected DWD H_SNOW unit {unit!r}; expected metres')
            lon,lat,a = np.asarray(lon),np.asarray(lat),np.asarray(a)
            if lon.size < 2 or lat.size < 2 or a.shape != (lat.size,lon.size):
                raise RuntimeError('Native ICON reader returned an invalid grid')
            dx,dy = float(np.median(np.diff(lon))),float(np.median(np.diff(lat)))
            if dx <= 0 or dy <= 0:
                raise RuntimeError('Expected increasing native-reader lon/lat axes')
            dest = np.full(SHAPE,np.nan,dtype=np.float32)
            reproject(a[::-1].astype('float32'), dest,
                      src_transform=from_origin(lon[0]-dx/2,lat[-1]+dy/2,dx,dy),
                      src_crs='EPSG:4326',src_nodata=np.nan,
                      dst_transform=TRANSFORM,dst_crs='EPSG:4326',dst_nodata=np.nan,
                      resampling=Resampling.average)
            dest = check_depth(dest,'ICON-D2 H_SNOW')
            source = {'date':str(day),'model':'DWD ICON-D2 H_SNOW',
                      'valid_utc':run.isoformat(),'lead_hours':0,'unit':'m',
                      'url':native.field_url(run,0,'H_SNOW')[0],
                      'remap':'native nearest to 0.02 deg, then average to 0.025 deg'}
            np.savez_compressed(snapshot,snow_depth_m=dest,
                                lon=WEST+(np.arange(WIDTH)+.5)*RES,
                                lat=NORTH-(np.arange(HEIGHT)+.5)*RES)
            write_json(metadata_path,source)
            LOG.info('Saved ICON snapshot %s',snapshot)
            return dest, source
        except Exception as exc:
            errors.append(f'{run.isoformat()}: {exc}')
            LOG.warning('ICON run failed: %s',errors[-1])
    raise RuntimeError(f'No complete native H_SNOW +0 run for {day}. '
                       f'DWD retains only recent runs. Errors: {errors}')


def anomaly(depth, normal, metric):
    valid = np.isfinite(depth) & np.isfinite(normal) & (normal >= .20)
    a = np.full(normal.shape,np.nan,dtype=np.float32)
    if metric == 'pct':
        a[valid] = 100*(depth[valid]/normal[valid]-1)
    elif metric == 'cm':
        a[valid] = 100*(depth[valid]-normal[valid])
    else:
        raise ValueError(metric)
    return a


def climatology(catalog, collection, target, cache, unit, out, audit):
    total = np.zeros(SHAPE,dtype=np.float64)
    n = np.zeros(SHAPE,dtype=np.uint8)
    # Missing individual days may be tolerated only if >=27 years remain per cell.
    failures = []
    for year in range(1991,2021):
        day = date(year,target.month,target.day)
        try:
            a = load_s3m(catalog,collection,day,cache,unit,out,audit)
        except S3MUnitError:
            raise
        except Exception as exc:
            LOG.error('S3M normal %s failed: %s',day,exc)
            failures.append({'date':str(day),'error':str(exc)})
            write_json(out/'climatology_failures.json',failures)
            if len(failures)>3:
                raise RuntimeError('More than three climatology years failed') from exc
            continue
        mask = np.isfinite(a)
        total[mask] += a[mask]
        n[mask] += 1
    mean = np.full(SHAPE,np.nan,dtype=np.float32)
    np.divide(total,n,out=mean,where=n>=27)
    if not np.isfinite(mean).any():
        raise RuntimeError('No grid cells with >=27 valid climatology years')
    np.savez_compressed(out/f's3m_normal_{target:%m%d}_1991_2020.npz',
                        snow_depth_m=mean,valid_years=n)
    return mean,n


def decorate(ax, day, source, small=False):
    from matplotlib import patheffects
    ax.set(xlim=(WEST,EAST),ylim=(SOUTH,NORTH),aspect=1.38,
           facecolor='#edf1f4',xticks=np.arange(6,18,2),yticks=np.arange(44,49))
    try:
        from mpl_toolkits.basemap import Basemap
        m = Basemap(projection='cyl',llcrnrlon=WEST,urcrnrlon=EAST,
                    llcrnrlat=SOUTH,urcrnrlat=NORTH,resolution='l',ax=ax)
        m.drawcountries(linewidth=.55,color='#687787')
        m.drawcoastlines(linewidth=.45,color='#687787')
    except Exception as exc:
        LOG.warning('Boundary layer unavailable: %s',exc)
    for name,x,y in CITIES:
        ax.plot(x,y,'.',ms=2,color='#26384b')
        t=ax.text(x+.06,y+.04,name,fontsize=5.8 if small else 8,color='#22303d')
        t.set_path_effects([patheffects.withStroke(linewidth=1.7,foreground='white')])
    ax.tick_params(labelsize=7 if small else 9)
    ax.set_title(f'{day:%d-%m-%Y} | {source}',loc='left',fontsize=9 if small else 13,
                 fontweight='bold')


def draw(ax, a, metric):
    from matplotlib.colors import TwoSlopeNorm
    norm = TwoSlopeNorm(vmin=-100 if metric=='pct' else -150,
                        vcenter=0,vmax=200 if metric=='pct' else 150)
    return ax.imshow(np.ma.masked_invalid(a),origin='upper',interpolation='nearest',
                     extent=(WEST,EAST,SOUTH,NORTH),cmap='RdBu',norm=norm)


def label(metric):
    return 'Afwijking t.o.v. 1991-2020 (' + ('%' if metric=='pct' else 'cm') + ')'


def save_map(a, day, metric, source, out):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12.5,6.7),layout='constrained')
    im=draw(ax,a,metric)
    decorate(ax,day,source)
    fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.055,pad=.07,
                 extend='both',label=label(metric))
    fig.suptitle('Sneeuwhoogte in de Alpen',fontsize=17,fontweight='bold')
    fig.text(.5,.002,'S3M-Alps / Eurac Research | DWD ICON-D2 (2026) | normaal >= 20 cm',
             ha='center',fontsize=8)
    fig.savefig(out/f'sneeuwhoogte_anomalie_{metric}_{day:%Y%m%d}.png',dpi=170)
    plt.close(fig)


def montage(maps, target, metric, sources, out):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(19.5,9.3),layout='constrained')
    im=None
    for year,ax in zip(range(2021,2027),axes.flat):
        day=date(year,target.month,target.day)
        if year not in maps:
            ax.set_axis_off()
            ax.text(.5,.5,f'{day:%d-%m-%Y}\nGeen geldige brondata',
                    transform=ax.transAxes,ha='center',va='center')
            continue
        im=draw(ax,maps[year],metric)
        decorate(ax,day,sources[year],small=True)
    if im is not None:
        fig.colorbar(im,ax=axes,orientation='horizontal',fraction=.035,pad=.04,
                     shrink=.55,extend='both',label=label(metric))
    fig.suptitle(f'Sneeuwhoogte in de Alpen | {target:%d-%m}, 2021-2026',
                 fontsize=18,fontweight='bold')
    fig.savefig(out/f'6_jaar_sneeuwhoogte_anomalie_{metric}.png',dpi=170)
    plt.close(fig)


def self_test():
    import tempfile
    normal=np.array([[.2,.5,.1],[1.,np.nan,.4]])
    depth=np.array([[.4,.0,.2],[1.,.1,np.nan]])
    pct=anomaly(depth,normal,'pct')
    assert np.isclose(pct[0,0],100) and pct[0,1]==-100
    assert np.isnan(pct[0,2]) and np.isnan(pct[1,1])
    assert np.isclose(anomaly(depth,normal,'cm')[0,0],20)
    assert s3m_factor('auto',{'unit_candidates':['cm']})==.01
    try:
        s3m_factor('auto',{'unit_candidates':[]})
    except S3MUnitError:
        pass
    else:
        raise AssertionError('Missing unit must fail')
    with tempfile.TemporaryDirectory() as tmp:
        a=np.full(SHAPE,np.nan,dtype=np.float32); a[30:60,90:150]=35
        save_map(a,date(2025,12,9),'pct','synthetic test',Path(tmp))
        assert len(list(Path(tmp).glob('*.png')))==1
    print('SELF-TEST OK (offline)')


def run(args):
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    cache=out/'cache'; cache.mkdir(exist_ok=True)
    target=date.fromisoformat(args.target_date)
    if target.year!=2026:
        raise ValueError('This six-year workflow expects a 2026 target date')
    audit=[]; failures=[]; maps={'cm':{},'pct':{}}; sources={}; stats=[]
    icon=None; icon_source=None
    try:
        if not args.skip_2026:
            try:
                icon,icon_source=native_icon(target,out,cache)
                audit.append(icon_source)
            except Exception as exc:
                LOG.exception('ICON-D2 current field failed; continue with S3M')
                (out/'2026_DATA_MISSING.txt').write_text(str(exc),encoding='utf-8')
                failures.append({'date':str(target),'error':str(exc)})
        # Fetch the transient ICON field BEFORE the historical S3M processing.
        catalog,collection=open_catalog()
        normal,_=climatology(catalog,collection,target,cache,args.s3m_unit,out,audit)
        for year in range(2021,2027):
            day=date(year,target.month,target.day)
            if year==2026 and icon is None:
                continue
            try:
                if year==2026:
                    depth=icon
                    hour=datetime.fromisoformat(icon_source['valid_utc']).strftime('%HZ')
                    source=f'ICON-D2 {hour} (voorlopig)'
                else:
                    depth=load_s3m(catalog,collection,day,cache,args.s3m_unit,out,audit)
                    source='S3M-Alps'
                sources[year]=source
                for metric in maps:
                    a=anomaly(depth,normal,metric)
                    maps[metric][year]=a
                    save_map(a,day,metric,source,out)
                    v=a[np.isfinite(a)]
                    stats.append({'year':year,'metric':metric,'pixels':int(v.size),
                                  'mean':float(v.mean()) if v.size else None,
                                  'median':float(np.median(v)) if v.size else None,
                                  'fraction_above_normal':float((v>0).mean()) if v.size else None})
            except S3MUnitError:
                raise
            except Exception as exc:
                LOG.exception('Failed to process %s',day)
                failures.append({'date':str(day),'error':str(exc)})
        for metric in maps:
            montage(maps[metric],target,metric,sources,out)
        write_json(out/'statistics.json',stats)
        (out/'NOTES.txt').write_text(
            '2021-2025: S3M compared with its own 1991-2020 normal.\n'
            '2026: uncalibrated ICON-D2 vs S3M, provisional.\n'
            'Reference: same calendar day, >=27 valid years; normal >=20 cm.\n'
            'Common plotting grid 0.025 degrees; model-to-model comparison, not observations.\n',
            encoding='utf-8')
        if failures:
            raise RuntimeError(f'Incomplete run: {len(failures)} failure(s); '
                               'successful maps remain in the artifact')
    except Exception:
        (out/'MAP_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        write_json(out/'source_audit.json',audit)
        write_json(out/'map_failures.json',failures)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target-date',default='2026-12-09')
    p.add_argument('--s3m-unit',default='auto',choices=('auto','m','cm','mm'))
    p.add_argument('--output',default='snow_anomaly_results')
    p.add_argument('--skip-2026',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__=='__main__':
    main()
