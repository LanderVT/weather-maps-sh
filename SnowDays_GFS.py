"""GFS 0.25 degree provider for the ECMWF snow-physics implementation.

Download the necessary GRIB messages by HTTP range from the NOAA AWS mirror
(or NOMADS), then crop to Europe during decoding. At 6-hour forecast endpoints use APCP for that exact interval,
never subtract successive interval accumulations. A run-total field is
accepted only if both endpoints are explicitly available.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
import os
import re
import numpy as np
import requests
import eccodes

MODEL_LABEL='GFS'
FILE_PREFIX='gfs'
FILTER_URL='https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl'
INDEX_BASE='https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod'
AWS_BASE='https://noaa-gfs-bdp-pds.s3.amazonaws.com'
LEVELS=('925','850','700')
STEP_HOURS=6
RUN_HOURS=(0,6,12,18)
# Union of all configured map regions plus the existing interpolation margin.
BOX=(1.0,18.0,42.0,55.0)


def filename(run, lead):
    return f'gfs.t{run:%H}z.pgrb2.0p25.f{lead:03d}'


def directory(run):
    return f'/gfs.{run:%Y%m%d}/{run:%H}/atmos'


def filter_params(run, lead):
    w,e,s,n=BOX
    params={'dir':directory(run),'file':filename(run,lead),'subregion':'',
            'leftlon':w,'rightlon':e,'bottomlat':s,'toplat':n,
            'var_TMP':'on','var_RH':'on','var_HGT':'on','var_APCP':'on','lev_surface':'on'}
    params.update({f'lev_{lv}_mb':'on' for lv in LEVELS})
    return params


def _get(gid,key,default=None):
    try:
        return eccodes.codes_get(gid,key)
    except Exception:
        return default


def _parse_index(text, lead):
    """Check index for every needed profile field and a valid APCP interval."""
    for var in ('TMP','RH','HGT'):
        for lv in LEVELS:
            if not re.search(rf':{var}:{lv} mb:',text):
                return False
    if lead == 0:
        return True
    return bool(re.search(rf':APCP:surface:(?:{lead-6}|0)-{lead} hour acc fcst(?::|$)',text))


def source_urls(run,lead):
    suffix=directory(run)+'/'+filename(run,lead)
    return (AWS_BASE+suffix,INDEX_BASE+suffix)


def get_index(session,run,lead):
    """Try NOAA's AWS mirror first, then NOMADS. Never mix run timestamps."""
    for url in source_urls(run,lead):
        try:
            r=session.get(url+'.idx',timeout=(10,30))
            if r.status_code!=200:
                continue
            if _parse_index(r.text,lead):
                return url,r.text
        except requests.RequestException as exc:
            print(f'GFS index {url}: {exc}',flush=True)
    return None


def newest_run(session, last_lead, day_windows, max_age):
    now=datetime.now(timezone.utc)
    latest=now.replace(hour=now.hour//6*6, minute=0,second=0,microsecond=0)
    for i in range(int(max_age//6)+2):
        run=latest-timedelta(hours=i*6)
        if (now-run).total_seconds()>max_age*3600:
            break
        lead=day_windows(run,now)[-1][1]
        start=day_windows(run,now)[0][0]
        if get_index(session,run,lead) and get_index(session,run,start):
            print(f'GFS run: {run:%Y-%m-%d %H} UTC; +{start}-{lead} available',flush=True)
            return run
        print(f'GFS {run:%Y%m%d%H}: incomplete index at +{lead}',flush=True)
    raise RuntimeError('No complete recent GFS run found on AWS/NOMADS')


def index_ranges(text,lead):
    rows=[line.split(':') for line in text.splitlines() if line.strip()]
    rows=[row for row in rows if len(row)>=6 and row[1].isdigit()]
    offsets=[int(row[1]) for row in rows]
    if any(b<a for a,b in zip(offsets,offsets[1:])):
        raise ValueError('GFS index offsets are not increasing')
    # A GRIB message can contain multiple submessages at the same offset.
    unique=list(dict.fromkeys(offsets))
    ends={start:(unique[i+1]-1 if i+1<len(unique) else None) for i,start in enumerate(unique)}
    seen=set()
    for row in rows:
        var,lv,period=row[3:6]
        wanted=var in ('TMP','RH','HGT') and lv in [x+' mb' for x in LEVELS]
        wanted |= (lead>0 and var=='APCP' and lv=='surface' and
                   period in (f'{lead-6}-{lead} hour acc fcst',f'0-{lead} hour acc fcst'))
        start=int(row[1])
        if wanted and start not in seen:
            seen.add(start)
            yield start,ends[start]


def range_download(session,run,lead,part):
    found=get_index(session,run,lead)
    if found is None: raise RuntimeError(f'No complete GFS index at +{lead}')
    url,index=found
    ranges=list(index_ranges(index,lead))
    if not ranges: raise ValueError('Empty GFS range index')
    with part.open('wb') as f:
        for start,end in ranges:
            for attempt in range(3):
                try:
                    r=session.get(url,headers={'Range':f'bytes={start}-{end if end is not None else ""}'},timeout=(15,120),stream=True)
                    with r:
                        r.raise_for_status()
                        if r.status_code!=206: raise ValueError('GFS server ignored HTTP Range')
                        data=r.content
                        if end is not None and len(data)!=end-start+1: raise ValueError('Truncated GFS GRIB message')
                        if not(data.startswith(b'GRIB') and data.endswith(b'7777')): raise ValueError('Invalid GFS GRIB message')
                    f.write(data)
                    break
                except (requests.RequestException,ValueError):
                    if attempt==2: raise
                    time.sleep(2**attempt)


def download_step(session, folder, run, lead):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'gfs_subset_{run:%Y%m%d%H}_{lead:03d}.grib2'
    from dwd_icon_native import valid_grib
    if valid_grib(path):
        os.utime(path,None)
        print(f"DATA CACHE HIT: {path.name}",flush=True)
        return path
    part=path.with_suffix('.part')
    # AWS byte-range messages are the default on cloud runners. If that
    # mirror is unavailable, try NOAA's regional filter for the same run.
    preference=os.getenv('GFS_DOWNLOAD_SOURCE','auto').lower()
    if preference not in ('auto','range','nomads'):
        raise ValueError('GFS_DOWNLOAD_SOURCE must be auto, range or nomads')
    modes=('range','nomads') if preference=='auto' else (preference,)
    errors=[]
    for mode in modes:
        try:
            if mode=='range':
                range_download(session,run,lead,part)
            else:
                time.sleep(float(os.getenv('GFS_REQUEST_PAUSE_S','1.0')))
                with session.get(FILTER_URL,params=filter_params(run,lead),timeout=(15,120),stream=True) as r:
                    r.raise_for_status()
                    with part.open('wb') as f:
                        for chunk in r.iter_content(1024*1024):
                            if chunk: f.write(chunk)
            if not valid_grib(part): raise ValueError('Response is not a complete GRIB2 file')
            part.replace(path)
            return path
        except (requests.RequestException,ValueError,RuntimeError) as exc:
            errors.append(f'{mode}: {exc}')
            print(f'GFS +{lead} {errors[-1]}',flush=True)
        finally:
            part.unlink(missing_ok=True)
    raise RuntimeError('; '.join(errors))


def grib_grid(gid, box):
    """Read geographic coordinates directly, respecting all GRIB scan modes."""
    lon=(np.asarray(eccodes.codes_get_array(gid,'longitudes'))+180)%360-180
    lat=np.asarray(eccodes.codes_get_array(gid,'latitudes'))
    z=np.asarray(eccodes.codes_get_values(gid),dtype=float)
    if _get(gid,'bitmapPresent',0):
        z[z==_get(gid,'missingValue',9999)]=np.nan
    w,e,s,n=box
    mask=(lon>=w-1e-6)&(lon<=e+1e-6)&(lat>=s-1e-6)&(lat<=n+1e-6)
    lon,lat,z=lon[mask],lat[mask],z[mask]
    x,ix=np.unique(np.round(lon,6),return_inverse=True)
    y,iy=np.unique(np.round(lat,6),return_inverse=True)
    if len(x)<4 or len(y)<4 or z.size!=x.size*y.size or np.unique(iy*x.size+ix).size!=z.size:
        raise ValueError('GFS subset is not a complete regular lon/lat grid')
    field=np.full((y.size,x.size),np.nan)
    field[iy,ix]=z
    if not np.isfinite(field).all():
        raise ValueError('GFS contains missing values in requested subset')
    return x,y,field


def interval_accumulations(records,lead):
    """Convert verified GRIB APCP intervals to mm and optional run total.

    records maps (startStep,endStep) to arrays in mm.
    """
    total=records.get((0,lead))
    interval=records.get((lead-STEP_HOURS,lead)) if lead else None
    if lead and interval is None and total is None:
        raise ValueError(f'GFS APCP +{lead}: neither exact 6h nor run accumulation exists')
    return interval,total


def read_step(path, box):
    match=re.search(r'_(\d{10})_(\d{3})\.grib2$',Path(path).name)
    if not match:
        raise ValueError(f'Cannot identify GFS forecast step: {path}')
    lead=int(match.group(2)); fields={}; records={}; x=y=None
    with Path(path).open('rb') as f:
        while (gid:=eccodes.codes_grib_new_from_file(f)) is not None:
            try:
                typ=_get(gid,'typeOfLevel',''); lv=str(_get(gid,'level',''))
                short=str(_get(gid,'shortName','')).lower()
                # WMO keys are more robust than centre-dependent shortNames.
                key=(_get(gid,'discipline'),_get(gid,'parameterCategory'),_get(gid,'parameterNumber'))
                param={(0,0,0):'t',(0,1,1):'r',(0,3,5):'gh'}.get(key)
                precip=key==(0,1,8) or short in ('tp','apcp')
                if precip and typ=='surface':
                    a,b=int(_get(gid,'startStep',-1)),int(_get(gid,'endStep',-1))
                    if _get(gid,'stepType','')!='accum' or b!=lead:
                        continue
                    if (a,b) not in ((0,lead),(lead-STEP_HOURS,lead)):
                        continue
                elif not (typ in ('isobaricInhPa','isobaricInPa') and param and (lv in LEVELS or str(int(lv)//100) in LEVELS)):
                    continue
                else:
                    if typ=='isobaricInPa': lv=str(int(lv)//100)
                    if lv not in LEVELS: continue
                xx,yy,z=grib_grid(gid,box)
                if x is None: x,y=xx,yy
                elif not(np.array_equal(x,xx) and np.array_equal(y,yy)):
                    raise ValueError('GFS fields have different grids')
                unit=str(_get(gid,'units','')).lower().replace(' ','')
                if precip:
                    if unit in ('m','mofwater'): z*=1000
                    elif not ('kg' in unit or unit=='mm'): raise ValueError(f'Unexpected GFS APCP units: {unit}')
                    records[a,b]=z
                else:
                    if param=='t' and unit not in ('k','kelvin'): raise ValueError(f'Unexpected GFS temperature units: {unit}')
                    if param=='r' and unit not in ('%','percent'): raise ValueError(f'Unexpected GFS RH units: {unit}')
                    if param=='gh' and unit not in ('gpm','m'): raise ValueError(f'Unexpected GFS height units: {unit}')
                    fields[param,lv]=z
            finally:
                eccodes.codes_release(gid)
    required={(p,lv) for p in ('t','r','gh') for lv in LEVELS}
    if not required.issubset(fields):
        raise ValueError(f'GFS +{lead}: missing pressure fields {required-set(fields)}')
    interval,total=interval_accumulations(records,lead)
    if lead==0: total=np.zeros((y.size,x.size))
    fields['interval_tp_mm','sfc']=interval
    fields['tp','sfc']=None if total is None else total/1000
    return x,y,fields


def configure(mod):
    mod.MODEL_LABEL='GFS'; mod.FILE_PREFIX='gfs'; mod.RUN_HOURS=RUN_HOURS
    mod.OUTPUT_DIR=mod.OUTPUT_DIR.parent/'GFS'
    mod.newest_run=lambda session,last_lead: newest_run(session,last_lead,mod.day_windows,mod.MAX_RUN_AGE_H)
    mod.download_step=lambda session,run,lead: download_step(session,mod.DATA_DIR,run,lead)
    mod.read_step=read_step


if __name__=='__main__':
    from run_ecmwf import run_model
    run_model('gfs')
