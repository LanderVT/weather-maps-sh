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
import re
import tempfile

import numpy as np
import requests
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject

STAC_URL = 'https://stac.eurac.edu/'
COLLECTION = 'S3M-Alps_HS'
COG_BASE = 'https://eo-adrop.s3.scientificnet.org/A-DROP/WP1/S3M-Alps_HS/'
S3M_FIRST = date(1950, 9, 1)
S3M_LAST = date(2025, 12, 31)
# Confirmed by the collection and HS_19501231 item supplied from Eurac.
S3M_UNIT_METADATA = {'eo:bands': [{'name': 'HS', 'common_name': 'HS [m]'}]}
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
    """Resolve exact daily items; no date-filter searches or bucket listing."""
    def __init__(self):
        self.session = session_with_retry()
        self.session.headers.update({'User-Agent': 'Alpine-snow-research/4.0'})
        # Do not depend on STAC availability for the published product units.
        self.collection = {'id': COLLECTION, 'summaries': S3M_UNIT_METADATA}
        self.stac_available = True
        try:
            collection = self.get_json(STAC_URL + 'collections/' + COLLECTION)
            if collection.get('id') != COLLECTION:
                raise RuntimeError('Unexpected STAC collection')
            self.collection = collection
        except Exception as exc:
            LOG.warning('STAC collection unavailable; use documented COG paths: %s', exc)

    def get_json(self, url):
        r = self.session.get(url, headers={'Accept': 'application/json'}, timeout=(10, 30))
        if not r.ok:
            raise RuntimeError(f'HTTP {r.status_code} {r.url}: {r.text[:350]}')
        return r.json()

    def resolve(self, day):
        if not S3M_FIRST <= day <= S3M_LAST:
            raise ValueError(f'S3M date {day} outside {S3M_FIRST} to {S3M_LAST}')
        item_id = f'HS_{day:%Y%m%d}'
        direct = COG_BASE + item_id + '_cog.tif'
        props = {'datetime': f'{day}T00:00:00Z',
                 'discovery': 'documented COG path inferred from HS_19501231'}
        asset = dict(S3M_UNIT_METADATA)
        # Exact item lookup follows the portal example. If it is blocked,
        # use the date-keyed object directly; its bytes are still verified.
        if self.stac_available:
            try:
                item = self.get_json(f'{STAC_URL}collections/{COLLECTION}/items/{item_id}')
                p = item.get('properties', {})
                if (item.get('id') != item_id or item.get('collection') != COLLECTION
                        or str(p.get('datetime', ''))[:10] != str(day)):
                    raise RuntimeError('STAC response has wrong item ID, collection or date')
                a = item['assets']['data']
                href = a['href']
                if not href.startswith('https://'):
                    raise RuntimeError('Expected HTTPS data asset')
                asset = {**S3M_UNIT_METADATA, **a}
                props = {**p, 'discovery': 'exact STAC item data asset'}
                return item_id, list(dict.fromkeys([href, direct])), asset, props
            except Exception as exc:
                LOG.warning('Exact STAC item %s unavailable; try %s: %s', item_id, direct, exc)
                if 'HTTP 403' in str(exc) or 'HTTP 401' in str(exc):
                    self.stac_available = False
        return item_id, [direct], asset, props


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
    """Read explicit unit fields and HS [m] from the STAC band metadata."""
    if not isinstance(meta, dict):
        return []
    found = [meta.get('unit'), meta.get('units')]
    for entry in (meta.get('title'), meta.get('common_name'), meta.get('name')):
        if isinstance(entry, str):
            match = re.fullmatch(r'HS\s*\[([^\]]+)\]', entry.strip(), flags=re.I)
            if match:
                found.append(match.group(1))
    for key in ('raster:bands', 'bands', 'eo:bands'):
        if isinstance(meta.get(key), list):
            for band in meta[key]:
                found += read_units(band)
    found += read_units(meta.get('summaries')) if isinstance(meta.get('summaries'), dict) else []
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


def download_cog(session, url, path):
    """Use the documented HTTPS GET; read a local GeoTIFF without range requests."""
    with session.get(url, stream=True, timeout=(15, 90)) as response:
        if not response.ok:
            raise RuntimeError(f'COG HTTP {response.status_code} {url}: {response.text[:350]}')
        chunks = response.iter_content(chunk_size=1024*1024)
        first = next(chunks, b'')
        if first[:4] not in (b'II*\x00', b'MM\x00*', b'II+\x00', b'MM\x00+'):
            raise RuntimeError(f'Not a TIFF response at {url}: {first[:150]!r}')
        n = len(first)
        with path.open('wb') as f:
            f.write(first)
            for chunk in chunks:
                if chunk:
                    f.write(chunk)
                    n += len(chunk)
        LOG.info('Downloaded %s (%d bytes)', path.name, n)


def with_s3m_raster(catalog, collection, day, unit, out, callback):
    """Download a local COG, check the unit and run the supplied raster callback."""
    item, urls, extra, props = find_s3m(catalog, day)
    errors = []
    for url in urls:
        LOG.info('S3M %s: %s', day, url)
        try:
            # A single complete download avoids GDAL HEAD/range requirements
            # and is efficient for sampling many points on the same COG.
            with tempfile.TemporaryDirectory(prefix='s3m-') as tmp:
                local = Path(tmp) / f'{item}_cog.tif'
                download_cog(catalog.session, url, local)
                with rasterio.open(local) as ds:
                    if ds.crs is None or ds.crs.to_epsg() != 4326:
                        raise RuntimeError(f'Unexpected S3M CRS: {ds.crs}')
                    if (ds.height, ds.width) != (1304, 2868):
                        raise RuntimeError(f'Unexpected S3M raster shape: {(ds.height, ds.width)}')
                    if not np.allclose(tuple(ds.transform)[:6], [.005, 0., 3.6, 0., -.005, 49.18],
                                       rtol=0., atol=1e-6):
                        raise RuntimeError(f'Unexpected S3M raster transform: {ds.transform}')
                    if ds.nodata != -9999:
                        raise RuntimeError(f'Unexpected S3M nodata: {ds.nodata}')
                    meta = raster_metadata(ds, extra, props, collection)
                    meta.update(date=str(day), item=item, url=url)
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
                                    'scale':ds.scales[0],'offset':ds.offsets[0],
                                    'discovery': props.get('discovery')}
        except S3MUnitError:
            raise
        except (requests.RequestException, rasterio.errors.RasterioIOError, RuntimeError) as exc:
            errors.append(f'{url}: {exc}')
            LOG.warning('S3M asset failed: %s', errors[-1])
    raise RuntimeError(f'Unable to open S3M raster {day}: {errors}')


def load_s3m(catalog, collection, day, cache, unit, out, audit):
    # Version cache entries because unit checks and provenance changed.
    path = cache/f'S3M_v4_{day:%Y%m%d}_{unit}.npy'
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
    fig.text(.5,.002,'S3M-Alps (CIMA / Eurac, A-DROP, CC BY-SA 4.0) | DWD ICON-D2 (2026) | normaal >= 20 cm',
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
    assert s3m_factor('auto', {'unit_candidates': read_units(S3M_UNIT_METADATA)}) == 1.
    resolver = S3MResolver.__new__(S3MResolver)
    resolver.stac_available = False
    item, urls, extra, props = resolver.resolve(date(1950,12,31))
    assert item == 'HS_19501231'
    assert urls == ['https://eo-adrop.s3.scientificnet.org/A-DROP/WP1/S3M-Alps_HS/HS_19501231_cog.tif']
    assert read_units(extra) == ['m']
    item, urls, _, _ = resolver.resolve(date(2025,12,9))
    assert urls[0].endswith('/HS_20251209_cog.tif')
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
            'S3M-Alps: CIMA / Eurac, A-DROP, CC BY-SA 4.0; https://edp-portal.eurac.edu/discovery/S3M-Alps_HS.\n'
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
