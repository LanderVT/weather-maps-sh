#!/usr/bin/env python3
"""Compute six Alpine snow-depth anomaly maps for December 9, 2021-2026.

Scientific basis:
  * S3M-Alps_HS: current (2021-2025) and normal (1991-2020), daily, 500 m;
  * DWD ICON-D2 H_SNOW: preliminary 2026 map only, as S3M ends 2025.

Outputs (if source data can be downloaded): 12 PNG maps (percentage and cm),
2 montage PNGs, climatology and statistics. The year 2026 map is explicitly
marked 'mixed-model/unadjusted' and cannot be interpreted as a homogeneous
model-to-model time series without a bias assessment.

Network access to S3M COG and DWD GRIB is required. Never generates fake maps.
"""
from __future__ import annotations
import argparse
import bz2
import csv
from datetime import date, datetime, timedelta, timezone
from html import unescape
import json
import logging
import math
from pathlib import Path
import re
import sys
import time
from urllib.parse import urljoin

import numpy as np
import requests
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

STAC_ENDPOINT = 'https://stac.eurac.edu/'
COLLECTION = 'S3M-Alps_HS'
DWD_BASE = 'https://opendata.dwd.de/weather/nwp/icon-d2/grib'
# Alpine map extent (EPSG:4326); 0.025 degrees is a 1.9-2.8 km plotting grid.
WEST, EAST, SOUTH, NORTH, RES = 5.0, 17.25, 43.65, 48.85, 0.025
WIDTH = round((EAST - WEST) / RES)
HEIGHT = round((NORTH - SOUTH) / RES)
TRANSFORM = from_origin(WEST, NORTH, RES, RES)
CITIES = [
    ('Genève', 6.145, 46.205), ('Chamonix', 6.869, 45.924),
    ('Zermatt', 7.749, 46.021), ('Zürich', 8.54, 47.38),
    ('Davos', 9.84, 46.80), ('St. Moritz', 9.84, 46.50),
    ('Innsbruck', 11.39, 47.26), ('Bolzano', 11.36, 46.50),
    ('Salzburg', 13.05, 47.80), ('Grenoble', 5.73, 45.19),
]
LOG = logging.getLogger('alps-snow')


def request_with_retry(session: requests.Session, url: str, *, timeout=90):
    last = None
    for attempt in range(4):
        try:
            reply = session.get(url, timeout=timeout)
            reply.raise_for_status()
            return reply
        except requests.RequestException as exc:
            last = exc
            if attempt < 3:
                time.sleep(min(2 ** attempt * 2, 12))
    raise RuntimeError(f'Could not download {url}: {last}')


def find_stac_asset(catalog, day: date):
    query = f'{day.isoformat()}T00:00:00Z/{day.isoformat()}T23:59:59Z'
    results = list(catalog.search(collections=[COLLECTION], datetime=query, max_items=5).items())
    if not results:
        raise FileNotFoundError(f'S3M-Alps snow-height raster missing for {day}')
    if len(results) > 1:
        LOG.warning('Found %d S3M STAC items for %s; selecting first.', len(results), day)
    item = results[0]
    asset = item.assets.get(COLLECTION)
    if asset is None:
        tif_assets = [a for a in item.assets.values() if '.tif' in a.href.lower()]
        if len(tif_assets) != 1:
            raise ValueError(f'Cannot determine S3M GeoTIFF asset for {day}: {list(item.assets)}')
        asset = tif_assets[0]
    href = asset.get_absolute_href() or asset.href
    if not href.startswith('https://'):
        href = f'https://eurac-eo.s3-eu-west-1.amazonaws.com/{COLLECTION}/{item.id}.tif'
    return item.id, href, asset.extra_fields


def unit_scale(unit: str, ds, extra: dict) -> float:
    if unit in ('m', 'cm', 'mm'):
        return {'m':1.,'cm':.01,'mm':.001}[unit]
    candidates = [*ds.units, ds.tags(1).get('unit'), ds.tags(1).get('units')]
    for band in extra.get('raster:bands', []):
        candidates += [band.get('unit'), band.get('units')]
    for val in candidates:
        if not val:
            continue
        v = str(val).lower().strip()
        if v in ('m','meter','metre','meters','metres'):
            return 1.
        if v in ('cm','centimeter','centimetre','centimeters','centimetres'):
            return .01
        if v in ('mm','millimeter','millimetre','millimeters','millimetres'):
            return .001
    raise RuntimeError('Cannot confirm S3M unit. Inspect the source and use --s3m-unit m|cm|mm.')


def grid_from_raster(src, factor: float, verbose=False):
    """Average-resample a georeferenced raster onto one shared Alpine 0.025deg grid."""
    if src.crs is None:
        raise ValueError('Raster has no CRS. Cannot place data on a map safely.')
    with WarpedVRT(src, crs='EPSG:4326', transform=TRANSFORM,
                   width=WIDTH, height=HEIGHT, resampling=Resampling.average,
                   dtype='float32', nodata=np.nan) as vrt:
        arr = vrt.read(1, masked=True).filled(np.nan).astype(np.float32)
    # Rasterio/GDAL do not automatically apply GeoTIFF band scale and offset.
    band_scale = src.scales[0] if src.scales else 1.0
    band_offset = src.offsets[0] if src.offsets else 0.0
    arr = (arr * band_scale + band_offset) * factor
    arr[~np.isfinite(arr)] = np.nan
    # Catch incorrect S3M unit / scale. Dec snow depth > 25m at 2km is implausible.
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise RuntimeError('Raster has no data in Alps bounding box.')
    p99 = float(np.percentile(finite, 99))
    if p99 > 25 or np.percentile(finite, 1) < -.05:
        raise RuntimeError(f'Inconsistent snow depth (p99={p99:.1f}m). Check units/nodata.')
    return np.maximum(0., arr)


def load_s3m(catalog, day: date, cache: Path, unit: str, audit: list):
    path = cache / f'S3M_{day:%Y%m%d}_{unit}.npy'
    if path.exists():
        return np.load(path)
    item_id, href, extra = find_stac_asset(catalog, day)
    LOG.info('%s S3M item %s', day, item_id)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                      GDAL_HTTP_MAX_RETRY='4', GDAL_HTTP_RETRY_DELAY='2',
                      CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.tiff'):
        with rasterio.open(href) as raster:
            factor = unit_scale(unit, raster, extra)
            arr = grid_from_raster(raster, factor)
    np.save(path, arr)
    audit.append({'date':str(day), 'model':'S3M-Alps_HS', 'item':item_id,
                  'url':href, 'unit_to_m':factor})
    return arr


def dwd_candidates(session, when: date):
    found=[]
    # Current rolling OpenData archive only; old cycles disappear within hours.
    for cycle in ('00','03','06','09','12','15','18','21'):
        base = f'{DWD_BASE}/{cycle}/h_snow/'
        try:
            html = request_with_retry(session, base, timeout=25).text
        except Exception as e:
            LOG.warning('No DWD listing for %s: %s', base, e)
            continue
        names = [unescape(n) for n in re.findall(r'href=["\']([^"\']+)["\']',html,flags=re.I)]
        for name in names:
            if 'regular-lat-lon' not in name or not name.endswith('h_snow.grib2.bz2'):
                continue
            match = re.search(r'_(\d{10})_(\d{3})_',name)
            if not match:
                continue
            run = datetime.strptime(match.group(1),'%Y%m%d%H').replace(tzinfo=timezone.utc)
            lead = int(match.group(2))
            valid = run + timedelta(hours=lead)
            if valid.date() != when or lead > 6:
                continue
            found.append((run, lead, valid, urljoin(base, name)))
    # Prefer +000 initial analysis, then most recent available near-zero lead.
    found.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    return found


def load_dwd_today(day: date, cache: Path, session, audit: list):
    grib_dir = cache / 'dwd'
    grib_dir.mkdir(parents=True, exist_ok=True)
    options = dwd_candidates(session,day)
    if not options:
        raise RuntimeError(f'No rolling ICON-D2 H_SNOW file available for {day}; '
                           'DWD removes old runs from open data. Run on the requested date.')
    run, lead, valid, url = options[0]
    grib = grib_dir / f'ICON_D2_{run:%Y%m%d%H}_{lead:03d}.grib2'
    if not grib.exists():
        LOG.info('Downloading ICON-D2 %s, +%dh valid %s',run,lead,valid)
        payload = request_with_retry(session, url,timeout=100).content
        if not payload:
            raise RuntimeError('Empty ICON-D2 response')
        try:
            if url.endswith('.bz2'):
                payload = bz2.decompress(payload)
        except OSError as e:
            raise RuntimeError(f'Invalid bz2 download {url}: {e}') from e
        grib.write_bytes(payload)
    with rasterio.open(grib) as ds:
        LOG.info('DWD GRIB source CRS %s, size %sx%s bands %s',ds.crs,ds.width,ds.height,ds.count)
        arr = grid_from_raster(ds,1.)  # DWD H_SNOW definition is metres.
    audit.append({'date':str(day),'model':'DWD_ICON_D2_H_SNOW','item':str(grib),
                  'url':url,'valid_utc':valid.isoformat(), 'lead_hours':lead})
    return arr, valid, lead


def compute_clim(catalog, cache: Path, unit: str, audit: list, month=12, day=9):
    # Exact calendar-day 1991-2020 climatology. No artificially interpolated dates.
    filename = cache / f'climatology_{month:02d}{day:02d}_1991_2020_{unit}.npz'
    if filename.exists():
        data=np.load(filename)
        return data['mean'],data['count']
    total=np.zeros((HEIGHT,WIDTH), dtype=np.float64)
    count=np.zeros((HEIGHT,WIDTH), dtype=np.uint8)
    for year in range(1991,2021):
        sample=load_s3m(catalog,date(year,month,day),cache,unit,audit)
        mask=np.isfinite(sample)
        total[mask]+=sample[mask]
        count[mask]+=1
    clim=np.full_like(total,np.nan,dtype=np.float32)
    good=count>=27  # Require 90% of normal years for pixel inclusion.
    clim[good]=(total[good]/count[good]).astype(np.float32)
    np.savez_compressed(filename,mean=clim,count=count)
    return clim,count


def anomaly(data,clim,*,metric='pct', minimum_normal_m=.20):
    good=np.isfinite(data)&np.isfinite(clim)&(clim>=minimum_normal_m)
    value=np.full_like(clim,np.nan,dtype=np.float32)
    if metric=='pct':
        value[good] = 100. * (data[good]/clim[good] - 1.)
    elif metric=='cm':
        value[good] = 100. * (data[good] - clim[good])
    else:
        raise ValueError(metric)
    return value


def decorate(ax, year:int, model:str, label_extra:str='',font_size=11):
    from matplotlib import patheffects
    ax.set_xlim(WEST,EAST)
    ax.set_ylim(SOUTH,NORTH)
    ax.set_aspect(1.35)
    ax.set_facecolor('#f0f3f5')
    try:
        from mpl_toolkits.basemap import Basemap
        m=Basemap(projection='cyl', llcrnrlon=WEST, urcrnrlon=EAST,
            llcrnrlat=SOUTH, urcrnrlat=NORTH, resolution='l',ax=ax)
        m.drawcountries(linewidth=.55,color='#64748b')
        m.drawcoastlines(linewidth=.45,color='#64748b')
    except Exception as exc:
        LOG.warning('Could not draw boundary layer: %s',exc)
    for name, lon, lat in CITIES:
        if lon<WEST or lon>EAST or lat<SOUTH or lat>NORTH:
            continue
        ax.plot([lon],[lat],marker='o',ms=1.8,color='#27344c')
        t=ax.text(lon+.07,lat+.04,name,fontsize=font_size-3,color='#17212d',
                  ha='left',va='center')
        t.set_path_effects([patheffects.withStroke(linewidth=2,foreground='white',alpha=.85)])
    ax.set_xticks(np.arange(6,18,2))
    ax.set_yticks([44,45,46,47,48])
    ax.tick_params(labelsize=font_size-3,colors='#506274')
    ax.set_title(f'9 DECEMBER {year}',size=font_size+5,weight='bold',loc='left',pad=7)
    ax.text(.99,1.017,model, transform=ax.transAxes,ha='right',va='bottom',
            color='#5a6473',fontsize=font_size-3)
    if label_extra:
        ax.text(.5,-.13,label_extra,transform=ax.transAxes,ha='center',
                va='top',fontsize=font_size-3,color='#b42318' if 'VOORLOPIG' in label_extra else '#64748b')


def make_single_map(values,year,metric,model,output: Path,provisional=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    fig,ax=plt.subplots(figsize=(14,7.1),facecolor='white')
    norm=TwoSlopeNorm(vmin=-100 if metric=='pct' else -150, vcenter=0,
                      vmax=200 if metric=='pct' else 150)
    display=np.ma.masked_invalid(values)
    im=ax.imshow(display,interpolation='nearest',origin='upper',
             extent=(WEST,EAST,SOUTH,NORTH), cmap='RdBu',norm=norm,alpha=.98)
    decorate(ax,year,model,
             'VOORLOPIG: ICON-D2 vergeleken met S3M-klimatologie (niet bias-gecorrigeerd)'
             if provisional else 'S3M-Alps vs. S3M-Alps 1991–2020',font_size=12)
    cb=fig.colorbar(im,ax=ax,orientation='horizontal',shrink=.75,pad=.12,aspect=35,extend='both')
    cb.set_label('Sneeuwhoogte-afwijking (%) t.o.v. 1991–2020' if metric=='pct'
                 else 'Sneeuwhoogte-afwijking (cm) t.o.v. 1991–2020', fontsize=12)
    fig.text(.5,.013,'Geen kleur: normale sneeuwhoogte < 20 cm of ontbrekende data  •  Bron: Eurac S3M-Alps; DWD ICON-D2 (alleen 2026)',
             ha='center',fontsize=9,color='#64748b')
    fig.subplots_adjust(left=.05,right=.97,top=.94,bottom=.18)
    filename=output/f'sneeuwhoogte_anomalie_{metric}_{year}1209.png'
    fig.savefig(filename,dpi=200,facecolor='white')
    plt.close(fig)
    LOG.info('Saved %s',filename)


def make_montage(anomalies:dict,metric:str,output:Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    fig,axs=plt.subplots(2,3,figsize=(19.5,9.3),facecolor='white',layout='constrained')
    norm=TwoSlopeNorm(vmin=-100 if metric=='pct' else -150,vcenter=0,
                      vmax=200 if metric=='pct' else 150)
    im=None
    for ax,year in zip(axs.flat,range(2021,2027)):
        if year not in anomalies:
            ax.set_facecolor('#f2f5f7')
            ax.text(.5,.5,'Geen brondata beschikbaar\nGeen kaart berekend',
                    transform=ax.transAxes,ha='center',va='center',fontsize=15)
            ax.set_xticks([]);ax.set_yticks([])
            ax.set_title(f'9 DECEMBER {year}',weight='bold',loc='left')
            continue
        display=np.ma.masked_invalid(anomalies[year])
        im=ax.imshow(display,interpolation='nearest',origin='upper',
                      extent=(WEST,EAST,SOUTH,NORTH),cmap='RdBu',norm=norm)
        decorate(ax,year,'ICON-D2 ⚠ (onafgesteld)' if year==2026 else 'S3M-Alps',font_size=10)
    if im:
        cb=fig.colorbar(im,ax=axs,orientation='horizontal',fraction=.035,pad=.04,
                        shrink=.5,aspect=45,extend='both')
        cb.set_label('Afwijking t.o.v. 1991–2020 (%)' if metric=='pct'
                      else 'Afwijking t.o.v. 1991–2020 (cm)')
    fig.suptitle('SNEEUWHOOGTE IN DE ALPEN  |  9 DECEMBER 2021–2026',
                 fontsize=18,weight='bold')
    filename=output/f'6_jaar_sneeuwhoogte_anomalie_{metric}.png'
    fig.savefig(filename,dpi=175,facecolor='white')
    plt.close(fig)
    LOG.info('Saved %s',filename)


def summary_stats(arr,year,metric):
    good=arr[np.isfinite(arr)]
    if good.size==0:
        return {'year':year,'metric':metric,'pixels':0}
    return {'year':year,'metric':metric,'pixels':int(good.size),
            'mean':float(good.mean()),'median':float(np.median(good)),
            'fraction_above_normal':float(np.mean(good>0)),
            'min_display':float(np.percentile(good,2)),
            'max_display':float(np.percentile(good,98))}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target-date',default='2026-12-09',
                    help='Target date for 2026 ICON-D2; defaults to 2026-12-09')
    ap.add_argument('--s3m-unit',default='auto',choices=('auto','m','cm','mm'))
    ap.add_argument('--output',default='snow_anomaly_results')
    ap.add_argument('--skip-2026',action='store_true',help='Produce only S3M maps 2021-25')
    ap.add_argument('--self-test',action='store_true',help='Offline math/plot sanity test; no actual source data')
    args=ap.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    cache=out/'cache'
    cache.mkdir(parents=True,exist_ok=True)
    if args.self_test:
        s=np.array([[.2,.4,np.nan],[1.,.0,.3]],dtype='float32')
        clim=np.array([[.2,.2,.2],[.5,.1,.1]],dtype='float32')
        z=anomaly(s,clim,metric='pct')
        assert np.isclose(z[0,0],0) and np.isclose(z[0,1],100)
        assert np.isclose(z[1,0],100) and np.isnan(z[1,1])
        assert np.isclose(anomaly(s,clim,metric='cm')[0,1],20)
        # Render a 2x3 map montage into a TEMP directory; never present this as real data.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            toy=np.full((HEIGHT,WIDTH),np.nan,dtype='float32')
            toy[30:60,90:170]=50
            make_single_map(toy,2025,'pct','SYNTHETIC TEST',Path(tmp))
            assert list(Path(tmp).glob('*.png'))
        print('SELF-TEST OK. No real observations or anomaly maps were generated.')
        return
    target=date.fromisoformat(args.target_date)
    audit=[]
    from pystac_client import Client
    LOG.info('Querying S3M-Alps STAC %s',STAC_ENDPOINT)
    catalog=Client.open(STAC_ENDPOINT)
    clim,count=compute_clim(catalog,cache,args.s3m_unit,audit,
                            month=target.month,day=target.day)
    pct_maps={}
    cm_maps={}
    stats=[]
    for year in range(2021,2026):
        day=date(year,target.month,target.day)
        source=load_s3m(catalog,day,cache,args.s3m_unit,audit)
        for metric, maps in (('pct',pct_maps),('cm',cm_maps)):
            value=anomaly(source,clim,metric=metric)
            maps[year]=value
            make_single_map(value,year,metric,'S3M-Alps',out)
            stats.append(summary_stats(value,year,metric))
    if not args.skip_2026:
        import requests
        try:
            session=requests.Session()
            source,valid,lead=load_dwd_today(target,cache,session,audit)
            for metric,maps in (('pct',pct_maps),('cm',cm_maps)):
                value=anomaly(source,clim,metric=metric)
                maps[2026]=value
                make_single_map(value,2026,metric,f'ICON-D2 {valid:%HZ} (+{lead}h)',
                                out,provisional=True)
                stats.append(summary_stats(value,2026,metric))
        except Exception as e:
            LOG.error('2026 source not available: %s. 2021-25 outputs still valid.',e)
            (out/'2026_DATA_MISSING.txt').write_text(str(e)+'\n',encoding='utf8')
    make_montage(pct_maps,'pct',out)
    make_montage(cm_maps,'cm',out)
    np.savez_compressed(out/f's3m_normal_{target.month:02d}{target.day:02d}_1991_2020.npz',
                        snow_depth_m=clim,valid_years=count)
    (out/'statistics.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf8')
    (out/'source_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
    notes='''WETENSCHAPPELIJKE AANDACHTSPUNTEN\n\n- 2021 t/m 2025: S3M-Alps_HS vs eigen 1991-2020 klimatologie, consistent.\n- 2026: DWD ICON-D2 H_SNOW vs S3M 1991-2020, niet onderling gekalibreerd.\n  Deze 2026 afwijking kan systematische modelverschillen bevatten.\n- S3M sneeuwhoogte is een reanalyse, geen directe waarneming.\n- Alleen kaartcellen met minstens 20 cm normale sneeuwhoogte worden weergegeven.\n- De referentie is het gemiddelde van precies 9 december in 1991-2020,\n  geaggregeerd naar ca. 2 km voordat anomalie wordt berekend.\n- S3M verwerkt elke kalenderdag, de ICON kaart gebruikt een specifieke UTC-modeltijd.\n- Zie source_audit.json voor exacte bestanden en geldigheid.\n- Ruimtelijke vergelijking en stationvalidatie zijn voor definitieve publicatie nodig.\n- S3M-Alps CC BY-SA 4.0, attributie: Eurac Research.\n'''
    (out/'LEESMIJ.txt').write_text(notes,encoding='utf8')
    print('Generated maps:',sorted(p.name for p in out.glob('*.png')))

if __name__=='__main__':
    main()
