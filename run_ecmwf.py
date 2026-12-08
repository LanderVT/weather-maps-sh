"""Standalone ECMWF, GFS or ICON-EU forecasts, using one shared snow calculation.

West/East zooms crop the very same numerical Alpine fields. The Benelux
region uses its own DEM. Hybrid's ECMWF copy remains unchanged by settings.
"""
from datetime import datetime, timezone, timedelta
import importlib.util
import json
import os
from pathlib import Path
from weather_regions import REGION_NAMES, REGION_EXTENTS
import requests
from weather_cache import map_files, restore_bundle, save_bundle

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'SnowDays_ECMWF.py'


def parse_areas(value):
    areas=tuple(a.strip().lower() for a in value.split(',') if a.strip())
    if not areas or len(set(areas))!=len(areas) or any(a not in REGION_NAMES for a in areas):
        raise ValueError('Areas must be a unique comma-separated subset of '+', '.join(REGION_NAMES))
    return areas


def run_model(model='ecmwf'):
    if model not in ('ecmwf','gfs','icon_eu'): raise ValueError(model)
    prefix=model.upper()
    spec=importlib.util.spec_from_file_location(model+'_standalone_science',SOURCE)
    if spec is None or spec.loader is None: raise RuntimeError(f'Cannot load {SOURCE}')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    if model=='gfs':
        from SnowDays_GFS import configure
        configure(mod)
    elif model=='icon_eu':
        from SnowDays_ICON_EU import configure
        configure(mod)
    out=Path(os.environ.get(prefix+'_OUTPUT_DIR',str(mod.OUTPUT_DIR)))
    out.mkdir(parents=True,exist_ok=True)
    if map_files(out): raise RuntimeError(f'{model} output folder is not empty')
    mod.OUTPUT_DIR=out
    mod.MAX_RUN_AGE_H=float(os.environ.get(prefix+'_MAX_RUN_AGE_H','24'))
    if not 1<=mod.MAX_RUN_AGE_H<=48: raise ValueError('Maximum run age must be 1..48h')
    # Same four views for GFS and ECMWF. Existing ground-snow settings unchanged.
    default='alps,full,alps_west,alps_east'
    areas=parse_areas(os.environ.get(prefix+'_AREAS',default))
    base_areas=tuple(a for a in ('alps','full') if a in areas or (a=='alps' and any(z.startswith('alps_') for z in areas)))
    mod.AREAS_TO_MAKE=base_areas
    make_ground=os.environ.get(prefix+'_GROUND_SNOW', '0' if model in ('gfs','icon_eu') else '1') != '0'
    mod.GROUND_AREAS=base_areas if make_ground else ()
    max_days=5 if model=='icon_eu' else 7
    mod.N_DAYS=int(os.environ.get(prefix+'_N_DAYS',str(max_days)))
    if not 1<=mod.N_DAYS<=max_days: raise ValueError(f'Number of forecast days must be 1..{max_days}')
    for area in base_areas:
        default_step='0.008' if area=='alps' else '0.012'
        step=float(os.environ.get(prefix+'_GRID_STEP_'+area.upper(),default_step))
        if not 0.004<=step<=0.04: raise ValueError('Grid step must be 0.004..0.04 deg')
        mod.GRID_STEP[area]=step
    mod.DPI=int(os.environ.get(prefix+'_DPI','200' if model=='ecmwf' else '150'))
    extra_dpi=int(os.environ.get(prefix+'_EXTRA_DPI','150'))
    if not 80<=extra_dpi<=400: raise ValueError('Extra map DPI must be 80..400')
    if not 80<=mod.DPI<=400: raise ValueError('DPI must be 80..400')
    mod.USE_ESRI_RELIEF=os.environ.get(prefix+'_ESRI_RELIEF','1')!='0'
    mod.LOGO_PATH=Path.home()/'logo-sneeuwhoogte.png'
    if not mod.LOGO_PATH.exists(): raise FileNotFoundError(mod.LOGO_PATH)
    from snow_dark_adapter import install_snowdays
    set_terrain=install_snowdays(mod,render_areas=areas,extra_dpi=extra_dpi)
    original_load_dem=mod.load_dem
    def load_dem_for_style(*args,**kwargs):
        x,y,dem=original_load_dem(*args,**kwargs)
        set_terrain(x,y,dem)
        return x,y,dem
    mod.load_dem=load_dem_for_style
    print(f'Standalone {prefix}: {areas=}, {base_areas=}, days={mod.N_DAYS}, dpi={mod.DPI}',flush=True)
    # Check upstream availability every hour, even on a cache hit. Never
    # reuse a forecast after its exact six-hour start window has advanced.
    now=datetime.now(timezone.utc)
    with requests.Session() as session:
        session.headers.update({'User-Agent': f'SneeuwhoogteNL-{prefix}-snowdays/1.3'})
        selected_run=mod.newest_run(session,24*(mod.N_DAYS+2))
    age=(datetime.now(timezone.utc)-selected_run).total_seconds()/3600
    if age>mod.MAX_RUN_AGE_H: raise RuntimeError(f'{prefix}: latest run is {age:.1f} h old')
    selected_windows=mod.day_windows(selected_run,now)
    days=len(selected_windows)
    expected=len(areas)*(2*days-1+(days if make_ground else 0))
    require_tables=base_areas
    if restore_bundle(model,selected_run,selected_windows,out,expected,require_tables):
        print(f'{prefix} OK: {expected} standalone forecast maps (reused)',flush=True)
        return
    # Freeze the exact run and windows chosen above for this calculation.
    mod.newest_run=lambda session,last_lead: selected_run
    mod.day_windows=lambda run,now: selected_windows
    # Explicit capture after the style adapter replaces the plotting functions.
    # Capture the original numerical daily fields of both base areas, not zooms.
    try:
        from alpine_snow_tables import install_module_capture
        install_module_capture(mod.__dict__)
    except ImportError:
        pass
    mod.main()
    found=map_files(out)
    if len(found)!=expected: raise RuntimeError(f'{prefix} produced {len(found)}/{expected} maps')
    if selected_run is None or selected_windows is None: raise RuntimeError('No selected run/windows')
    meta={'forecast_start_utc':(selected_run+timedelta(hours=selected_windows[0][0])).isoformat(),
          'forecast_end_utc':(selected_run+timedelta(hours=selected_windows[-1][1])).isoformat(),
          'generated_utc':datetime.now(timezone.utc).isoformat(),
          'model_runs_utc':{prefix:selected_run.isoformat()},'map_count':len(found),'areas':list(areas),
          'days':days,'grid_steps_deg':{a:mod.GRID_STEP['alps' if a.startswith('alps_') else a] for a in areas},
          'dpi':mod.DPI,'extra_dpi':extra_dpi,'ground_snow':make_ground,'region_extents':{a:REGION_EXTENTS[a] for a in areas}}
    (out/'forecast_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    save_bundle(model,selected_run,selected_windows,out,expected,require_tables)
    print(f'{prefix} OK: {len(found)} standalone forecast maps',flush=True)


def main():
    run_model('ecmwf')

if __name__=='__main__':
    main()
