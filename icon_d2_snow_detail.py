"""DEM-downscaled standalone ICON-D2 snowfall, using the existing Hybrid science.

The native DWD grid and forecast timestamps are not changed. The SnowDays
ICON-D2 3-hour fields are distributed proportionally over overlapping local
calendar-day windows. The same 0.008-degree DEM as Hybrid is used by default.
The original SnowAll snowfall path remains the fallback if these inputs fail.
"""
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import numpy as np


def aggregate_windows(items, windows, step_hours):
    """Sum each interval exactly once, splitting only at day/start boundaries."""
    windows = list(windows)
    if not windows or any(a >= b for a,b in windows) or any(b != c for (_,b),(c,_) in zip(windows,windows[1:])):
        raise ValueError('ICON-D2 snowfall windows must be contiguous and positive')
    if step_hours <= 0:
        raise ValueError('Invalid native interval length')
    start, end = windows[0][0], windows[-1][1]
    coverage = np.zeros(len(windows), dtype=int)
    daily = None
    prev = start // step_hours * step_hours
    x = y = land = None
    for item in items:
        a,b = int(item['a']),int(item['b'])
        if a != prev or b-a != step_hours:
            raise ValueError(f'Unexpected ICON-D2 source interval +{a}-{b}h, expected +{prev}-{prev+step_hours}h')
        prev=b
        xx,yy = np.asarray(item['xf']),np.asarray(item['yf'])
        mask=np.asarray(item['land'],dtype=bool)
        snow=np.asarray(item['snow_cm'],dtype=float)
        if snow.shape != (yy.size,xx.size) or mask.shape != snow.shape:
            raise ValueError('ICON-D2 downscaled field/grid mismatch')
        if not np.isfinite(snow[mask]).all() or np.any(snow[mask]<0):
            raise ValueError('Missing or negative ICON-D2 snowfall in valid cells')
        if daily is None:
            x,y,land=xx.copy(),yy.copy(),mask.copy()
            daily=[np.zeros(snow.shape,dtype=float) for _ in windows]
        elif not (np.array_equal(xx,x) and np.array_equal(yy,y) and np.array_equal(mask,land)):
            raise ValueError('ICON-D2 target geometry changed across timesteps')
        for i,(lo,hi) in enumerate(windows):
            overlap=max(0,min(b,hi)-max(a,lo))
            if overlap:
                daily[i] += np.where(land,snow,0.0)*(overlap/step_hours)
                coverage[i] += overlap
    if daily is None or prev != ((end+step_hours-1)//step_hours)*step_hours or not np.array_equal(coverage,[b-a for a,b in windows]):
        raise RuntimeError(f'Incomplete downscaled ICON-D2 snow intervals: {coverage.tolist()}')
    if not land.any():
        raise ValueError('No valid downscaled ICON-D2 land cells')
    # Keep zero-snow land cells in the numeric table; only plotting masks them.
    daily=[np.where(land,s,np.nan) for s in daily]
    cumulative=np.where(land,np.sum(np.stack(daily),axis=0),np.nan)
    return x,y,land,daily,cumulative


def prepare(session, run, windows, output_dir, grid_step, dpi):
    """Load exactly the already-used Hybrid ICON-D2 science module."""
    source=Path(__file__).resolve().with_name('SnowDays_ICON-D2.py')
    spec=importlib.util.spec_from_file_location('icon_d2_detail_science',source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot import {source}')
    science=importlib.util.module_from_spec(spec);spec.loader.exec_module(science)
    science.GRID_STEP=grid_step
    science.OUTPUT_DIR=Path(output_dir)
    science.DPI=dpi
    science.SHOW_RAIN=False
    step=int(science.STEP_HOURS)
    start,end=windows[0][0],windows[-1][1]
    steps=list(range(start//step*step,((end+step-1)//step)*step+1,step))
    if steps[-1]>science.MAX_LEAD:
        raise ValueError('Requested snowfall exceeds the model lead range')
    extent=science.AREA_LIMITS['alps']
    dx,dy,dem=science.load_dem(session,extent)
    x,y,land,daily,cumulative=aggregate_windows(science.iterate_steps(session,run,steps,'alps'),windows,step)
    if not (np.array_equal(x,dx) and np.array_equal(y,dy) and dem.shape==land.shape):
        raise ValueError('ICON-D2 detailed snowfall and DEM are misaligned')
    print(f'ICON-D2 DEM downscaling: {x.size} x {y.size} at {grid_step:g} deg; {len(windows)} day windows; {step}h inputs',flush=True)
    maps=[(f'dag{i:02d}',a,b,field) for i,((a,b),field) in enumerate(zip(windows,daily),1)]
    maps.append(('cumulatief',start,end,cumulative))
    return science,x,y,dem,maps


def render(prepared, area, run, name, start, end, snowfall, extent):
    """Numerical tables and maps are derived from the exact same DEM field."""
    from snow_dark_adapter import render_snowdays, terrain_for_display
    from alpine_snow_tables import register_dem, capture_numeric_field
    science,x,y,dem,_=prepared
    terrain_for_display(x,y,dem)
    if name.startswith('dag'):
        ok=register_dem(x,y,dem) and capture_numeric_field(snowfall,x,y,area,run,start,end,'icon_d2')
        print(f'ALPINE CAPTURE ICON-D2 DEM +{start}-{end}: {"OK" if ok else "NO DATA"}',flush=True)
    # rain is only the product selector in this renderer (SHOW_RAIN=False).
    # Never label snowfall as the on-ground snow product.
    render_snowdays(science,snowfall,x,y,extent,area,run,start,end,
                    rain=0.,total=(name=='cumulatief'),terrain=dem)
