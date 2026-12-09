#!/usr/bin/env python3
"""Compare archived ICON-D2 snow depth against S3M-Alps (not observations)."""
from __future__ import annotations

import argparse
from datetime import date
import logging
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
import requests
from pyproj import CRS, Transformer

from alps_snow_anomaly import (open_catalog, with_s3m_raster, write_json,
                              session_with_retry, to_metres, S3MUnitError)

LOCATIONS = [
    ('Chamonix',45.9237,6.8694), ('Zermatt',46.0207,7.7491),
    ('Verbier',46.0968,7.2290), ('Bettmeralp',46.3940,8.0670),
    ('Grimselpass',46.5610,8.3370), ('Andermatt',46.6357,8.5940),
    ('Davos',46.8054,9.8360), ('Weissfluhjoch',46.8288,9.8078),
    ('St. Moritz',46.4972,9.8377), ('Engelberg',46.8200,8.4090),
    ('Lech am Arlberg',47.2082,10.1418), ('Kuehtai',47.2138,11.0161),
    ('Obergurgl',46.8703,11.0274), ('Soelden',46.9656,11.0076),
    ('Schladming',47.3926,13.6890), ('Kitzbuehel',47.4461,12.3922),
    ('Bormio',46.4679,10.3750), ("Cortina d'Ampezzo",46.5377,12.1357),
]
API = 'https://historical-forecast-api.open-meteo.com/v1/forecast'
LOG = logging.getLogger('icon-s3m')


def study_dates(dense=False, december_window=False):
    if december_window:
        return [date(y,12,d) for y in (2023,2024,2025) for d in (1,5,9,13,17,21,25)]
    return [date(y,m,d) for y in (2024,2025) for m in (1,2,3,4,5,12)
            for d in ((5,15,25) if dense else (15,))]


class APIError(RuntimeError):
    def __init__(self,status,message):
        super().__init__(f'Open-Meteo HTTP {status}: {message}')
        self.status=status


def fetch_group(session, day, locations, model):
    params = dict(latitude=','.join(str(p[1]) for p in locations),
                  longitude=','.join(str(p[2]) for p in locations),
                  start_date=str(day),end_date=str(day),hourly='snow_depth',
                  models=model,timezone='UTC',
                  elevation=','.join(['nan']*len(locations)),
                  cell_selection='nearest')
    r = session.get(API,params=params,timeout=(20,120))
    if not r.ok:
        raise APIError(r.status_code,r.text[:2000])
    data = r.json()
    if isinstance(data,dict):
        if data.get('error'):
            raise APIError(400,str(data.get('reason',data)))
        data=[data]
    if not isinstance(data,list) or len(data)!=len(locations):
        raise RuntimeError(f'Expected {len(locations)} responses, received {type(data).__name__} '
                           f'with length {len(data) if isinstance(data,list) else "unknown"}')
    # Open-Meteo returns results in the same order as requested coordinates.
    out={}
    for loc,response in zip(locations,data):
        if response.get('error'):
            raise APIError(400,str(response.get('reason',response)))
        hourly=response.get('hourly',{})
        units=response.get('hourly_units',{})
        key='snow_depth' if 'snow_depth' in hourly else f'snow_depth_{model}'
        if key not in hourly or to_metres(units.get(key))!=1.:
            raise RuntimeError(f'{loc[0]}: no metre-valued snow_depth in API response; '
                               f'fields={list(hourly)}, units={units}')
        times=hourly.get('time',[]); depths=hourly[key]
        if len(times)!=len(depths):
            raise RuntimeError(f'{loc[0]}: inconsistent hourly array lengths')
        z=dict(zip(times,depths))
        def at(hour):
            value=z.get(f'{day}T{hour:02d}:00')
            if value is None:
                return np.nan
            value=float(value)
            return max(0.,value) if np.isfinite(value) and -.05<=value<=25 else np.nan
        lat=float(response['latitude']); lon=float(response['longitude'])
        if abs(lat-loc[1])>.1 or abs(lon-loc[2])>.15:
            raise RuntimeError(f'{loc[0]}: unexpected model coordinates {lat}, {lon}')
        elevation=response.get('elevation')
        out[loc[0]]={'icon_00_m':at(0),'icon_12_m':at(12),
                     'icon_lat':lat,'icon_lon':lon,
                     'icon_alt_m':float(elevation) if elevation is not None else np.nan}
    return out


def request_icon_day(session, day, model):
    """Try a batch first, then individual locations only for a HTTP 400.

    Never silently fall back to a different weather model or an ERA5 field.
    """
    try:
        return fetch_group(session,day,LOCATIONS,model),[]
    except APIError as exc:
        if exc.status!=400:
            raise
        LOG.warning('Batch request rejected: %s. Trying one location at a time.',exc)
        errors=[]; result={}
        for location in LOCATIONS:
            try:
                result.update(fetch_group(session,day,[location],model))
            except Exception as e:
                errors.append({'date':str(day),'site':location[0],'error':str(e)})
                LOG.warning('%s: %s',location[0],e)
                # A rate limit is not a coordinate error: stop hitting the API.
                if isinstance(e,APIError) and e.status==429:
                    break
            time.sleep(.1)
        if not result:
            raise RuntimeError(f'All locations failed after batch error {exc}. '
                               f'Single-location errors: {errors[:3]}')
        return result,errors


def s3m_at_sites(ds,factor,icon):
    result={}
    for name,entry in icon.items():
        lon=entry['icon_lon']; lat=entry['icon_lat']
        local=CRS.from_proj4(f'+proj=aeqd +lat_0={lat} +lon_0={lon} '
                             '+datum=WGS84 +units=m +no_defs')
        trans=Transformer.from_crs(local,ds.crs,always_xy=True)
        offsets=np.arange(-800,801,400)
        coords=[trans.transform(float(x),float(y)) for y in offsets for x in offsets]
        values=[]
        for x,y in coords:
            if not (ds.bounds.left<=x<ds.bounds.right and ds.bounds.bottom<y<=ds.bounds.top):
                continue
            row=next(ds.sample([(x,y)],indexes=1,masked=True))
            v=row[0]
            if not np.ma.is_masked(v) and np.isfinite(v):
                values.append(float(v))
        v=(np.asarray(values,dtype=float)*ds.scales[0]+ds.offsets[0])*factor
        if v.size and (v.min()<-.05 or np.percentile(v,99)>25):
            raise RuntimeError(f'Invalid S3M depth at {name}; check scale/unit/nodata')
        v=np.maximum(v,0)
        result[name]={'s3m_m':float(v.mean()) if v.size>=10 else np.nan,
                      's3m_sd_m':float(v.std()) if v.size>=10 else np.nan,
                      'valid_s3m_pixels':int(v.size)}
    return result


def metrics(frame,key,group):
    good=frame[[key,'s3m_m']].dropna()
    x=good['s3m_m'].to_numpy(dtype=float); y=good[key].to_numpy(dtype=float)
    n=len(x)
    if n==0:
        return {'group':group,'n':0}
    e=y-x; snow=np.maximum(x,y)>=.10
    return {'group':group,'n':n,'bias_m':float(e.mean()),
            'mae_m':float(np.abs(e).mean()),'rmse_m':float(np.sqrt((e**2).mean())),
            'r':float(np.corrcoef(x,y)[0,1]) if n>1 and x.std()>0 and y.std()>0 else np.nan,
            'snow_n':int(snow.sum()),
            'snow_bias_m':float(e[snow].mean()) if snow.any() else np.nan,
            'snow_rmse_m':float(np.sqrt((e[snow]**2).mean())) if snow.any() else np.nan}


def save_results(frame,out):
    import matplotlib.pyplot as plt
    frame.to_csv(out/'pairs.csv',index=False)
    summary=[metrics(frame,'icon_00_m','All pairs, 00 UTC'),
             metrics(frame,'icon_12_m','All pairs, 12 UTC')]
    for label,g in frame.groupby('elevation_class',observed=True):
        summary.append(metrics(g,'icon_00_m',f'Elevation {label}'))
    for site,g in frame.groupby('site'):
        summary.append(metrics(g,'icon_00_m',f'Site: {site}'))
    pd.DataFrame(summary).to_csv(out/'statistics.csv',index=False)
    good=frame.dropna(subset=['s3m_m','icon_00_m'])
    key='icon_00_m'; hour='00 UTC'
    if good.empty:
        good=frame.dropna(subset=['s3m_m','icon_12_m']);key='icon_12_m';hour='12 UTC'
    if good.empty:
        raise RuntimeError('No finite matched S3M/ICON snow depths; inspect pairs.csv')
    x=good['s3m_m']*100;y=good[key]*100
    upper=max(100,float(max(x.max(),y.max())*1.1))
    fig,ax=plt.subplots(figsize=(7.2,6.1),layout='constrained')
    if good['icon_alt_m'].notna().any():
        # Unknown elevations remain on the scatter in neutral grey.
        mask=good['icon_alt_m'].notna()
        sc=ax.scatter(x[mask],y[mask],c=good.loc[mask,'icon_alt_m'],s=25,cmap='viridis',alpha=.7)
        ax.scatter(x[~mask],y[~mask],color='grey',s=25,alpha=.7)
        fig.colorbar(sc,ax=ax,label='ICON grid elevation (m)')
    else:
        ax.scatter(x,y,s=25,alpha=.7)
    ax.plot([0,upper],[0,upper],'--',color='.4')
    ax.set(xlim=(0,upper),ylim=(0,upper),xlabel='S3M-Alps snow depth (cm)',
           ylabel=f'ICON-D2 snow depth (cm; {hour})',title='ICON-D2 versus S3M-Alps')
    ax.grid(alpha=.2)
    fig.savefig(out/'scatter.png',dpi=170);plt.close(fig)
    site=good.assign(bias_cm=(good[key]-good['s3m_m'])*100).groupby('site')['bias_cm'].mean().sort_values()
    fig,ax=plt.subplots(figsize=(9,6.5),layout='constrained')
    ax.barh(site.index,site.values);ax.axvline(0,color='.4')
    ax.set(xlabel='Mean ICON-D2 minus S3M-Alps (cm)',title=f'Site bias | {hour}')
    fig.savefig(out/'bias_by_site.png',dpi=170);plt.close(fig)
    s=metrics(good,key,hour)
    report=(f'ICON-D2 vs S3M-Alps | {hour}\n'
            f'{good.date.nunique()} days, {good.site.nunique()} sites, {len(good)} pairs\n'
            f'Bias: {s["bias_m"]*100:.1f} cm; RMSE: {s["rmse_m"]*100:.1f} cm; '
            f'MAE: {s["mae_m"]*100:.1f} cm; r={s["r"]:.3f}\n\n'
            'Exploratory model intercomparison, not independent station validation.\n'
            'S3M footprint: 5x5 samples at 400 m intervals, an approximate area average.\n'
            'Historical ICON archive may contain model/version changes; compare 00 and 12 UTC.\n'
            'No spatial bias correction or extrapolation to unsampled locations is justified.\n')
    (out/'REPORT.txt').write_text(report,encoding='utf-8');print(report)


def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    dates=study_dates(args.dense,args.december_window)
    s=session_with_retry(); failures=[]; rows=[]; audit=[]
    meta={'dates_requested':[str(d) for d in dates],'locations':LOCATIONS,
          'model':args.model,'s3m_unit':args.s3m_unit}
    try:
        catalog,collection=open_catalog()
        for i,day in enumerate(dates,1):
            print(f'[{i}/{len(dates)}] {day}: fetching ICON and S3M',flush=True)
            try:
                icon,errors=request_icon_day(s,day,args.model)
                failures.extend(errors)
                result,source=with_s3m_raster(catalog,collection,day,args.s3m_unit,out,
                                             lambda ds,factor:s3m_at_sites(ds,factor,icon))
                audit.append(source)
                for name,entry in icon.items():
                    rows.append({'date':str(day),'site':name,'s3m_item':source['item'],
                                 **entry,**result[name]})
                print(f'  {len(icon)} locations returned',flush=True)
            except S3MUnitError:
                # Unit is a product-level blocker. No need to query 20 more dates.
                raise
            except Exception as exc:
                failures.append({'date':str(day),'error':str(exc)})
                LOG.error('%s failed: %s',day,exc)
            time.sleep(.4)
        if not rows:
            raise RuntimeError('No dates matched; see run_metadata.json for full API responses')
        frame=pd.DataFrame(rows)
        frame['elevation_class']=pd.cut(frame['icon_alt_m'],
            [-100,1000,1500,2000,2500,10000],
            labels=['<1000 m','1000-1500 m','1500-2000 m','2000-2500 m','>2500 m'])
        save_results(frame,out)
        good=frame.dropna(subset=['icon_00_m','s3m_m'])
        if good.date.nunique()<6:
            LOG.warning('Fewer than 6 days with valid 00 UTC pairs: bias is not robust')
        if failures:
            LOG.warning('%d failed dates or locations; inspect run_metadata.json',len(failures))
    except Exception:
        (out/'VALIDATION_ERROR.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if rows:
            pd.DataFrame(rows).to_csv(out/'pairs_partial.csv',index=False)
        raise
    finally:
        write_json(out/'run_metadata.json',{**meta,'failures':failures,
                                          's3m_sources':audit,'rows_returned':len(rows)})


def self_test():
    f=pd.DataFrame({'s3m_m':[.2,.4,.8],'icon_00_m':[.3,.5,.9]})
    m=metrics(f,'icon_00_m','test')
    assert np.isclose(m['bias_m'],.1) and np.isclose(m['r'],1)
    assert len(study_dates(december_window=True))==21
    assert len(study_dates())==12 and len(study_dates(dense=True))==36
    class Response:
        ok=True
        def json(self):
            return [{'latitude':lat,'longitude':lon,'elevation':1200,
                     'hourly_units':{'snow_depth':'m'},
                     'hourly':{'time':['2025-12-09T00:00','2025-12-09T12:00'],
                               'snow_depth':[.5,.4]}}
                    for _,lat,lon in LOCATIONS[:2]]
    class Session:
        def get(self,url,params,timeout):
            assert params['elevation']=='nan,nan'
            assert params['models']=='dwd_icon_d2'
            return Response()
    res=fetch_group(Session(),date(2025,12,9),LOCATIONS[:2],'dwd_icon_d2')
    assert res['Chamonix']['icon_00_m']==.5
    print('SELF-TEST OK (offline: metrics, date selection, API parameter formatting)')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--s3m-unit',choices=['auto','m','cm','mm'],default='auto')
    p.add_argument('--model',default='dwd_icon_d2')
    p.add_argument('--dense',action='store_true')
    p.add_argument('--december-window',action='store_true')
    p.add_argument('--output',default='comparison_results')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if args.self_test:
        self_test()
    else:
        run(args)
