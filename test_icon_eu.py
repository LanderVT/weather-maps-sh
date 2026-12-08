"""Offline ICON-EU physics, native subset, cache and integration checks."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import types
import numpy as np
import SnowDays_ICON_EU as eu
import alpine_snow_tables as tables
import weather_cache as cache


def test_runs_and_windows():
    run=datetime(2026,12,8,6,tzinfo=timezone.utc)
    now=run+timedelta(hours=7)
    url,name=eu.field_url(run,120,'tot_prec')
    assert url=='https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/TOT_PREC/r/2026-12-08T06%3A00/s/PT120H00M.grib2'
    assert name=='icon-eu-native_2026120806_120_TOT_PREC.grib2'
    probed=[]
    def available(session,url):
        probed.append(url)
        return '2026-12-08T06%3A00' in url
    assert eu.newest_run(None,now=now,exists=available)==run
    assert all('T09%3A00' not in u for u in probed)
    for hour in (0,6,12,18):
        r=run.replace(hour=hour)
        for age in range(25):
            wins=eu.day_windows(r,r+timedelta(hours=age))
            assert 1<=len(wins)<=5
            assert wins[0][0]==age//6*6 and wins[-1][1]<=120
            assert all(a<b and a%6==b%6==0 for a,b in wins)
            assert all(b==c for (_,b),(c,_) in zip(wins,wins[1:]))
    print('PASS: ICON-EU v1 URLs, full main runs, all UTC windows inside +120h')


def test_native():
    xx,yy=np.meshgrid(np.arange(4.4,7.61,.1),np.arange(45.4,48.61,.1))
    lon=xx.ravel(); lat=yy.ravel()
    # Mimic native staggered cell centers rather than an aligned raster.
    lon=lon+.025*(np.arange(lon.size)%2)
    grid=eu.NativeSubset(lon,lat,'grid-a',bounds=(5,7,46,48),step=.04)
    values=2*lon+3*lat
    z=grid.interpolate(grid.subset(values,'grid-a'))
    assert np.allclose(z,2*grid.x[None,:]+3*grid.y[:,None],atol=1e-4)
    try: grid.subset(values,'grid-b')
    except ValueError: pass
    else: raise AssertionError('UUID mismatch accepted')
    line=eu.snowline(np.array([1800.,np.nan]),np.array([270.,268.]),np.array([100.,100.]),np.array([1200.,1000.]))
    assert line[0]==1800 and line[1]<1000
    print('PASS: linear native-grid remap, UUID check and missing snowline fallback')


def test_regional_cache_and_physics():
    run=datetime(2026,12,8,6,tzinfo=timezone.utc)
    with TemporaryDirectory() as td:
        folder=Path(td)
        # Synthetic reduced files matching the exact production coordinates.
        w,e,s,n=eu.BOUNDS
        x=np.linspace(w,e,int(round((e-w)/eu.STEP))+1)
        y=np.linspace(s,n,int(round((n-s)/eu.STEP))+1)
        shape=(y.size,x.size)
        for lead,tp in ((0,0),(6,10),(12,14)):
            np.savez_compressed(folder/f'icon-eu-subset_{run:%Y%m%d%H}_{lead:03d}_{eu.CACHE_VERSION}.npz',
                 x=x,y=y,tp=np.full(shape,tp,dtype=np.float32),limit=np.full(shape,1000.,dtype=np.float32),
                 temp=np.full(shape,-5.,dtype=np.float32),orog=np.full(shape,1000.,dtype=np.float32))
        def no_download(*args): raise AssertionError('cached regional fields should avoid full-Europe downloads')
        a,b=np.array([5.2,5.3]),np.array([46.,46.1]);dem=np.array([[600.,1000.],[1400.,np.nan]])
        mod=types.SimpleNamespace(DATA_DIR=folder,AREA_LIMITS={'alps':(5,6,46,47)},GRID_STEP={'alps':.008},DEM_ZOOM={'alps':9},
             load_dem=lambda *args:(a,b,dem),precip_factor=lambda *args:np.ones(dem.shape),SNOW_BAND_M=200,
             VARIABLE_DENSITY=False,SNOW_CM_PER_MM=1.)
        with patch.object(eu.RegionalFields,'_native',no_download):
            items=list(eu.iterate_steps(mod,None,run,[0,6,12],'alps',False))
            assert len(items)==2
            assert np.allclose(items[0]['snow_cm'],[[0,5],[10,0]])
            assert np.allclose(items[1]['snow_cm'],[[0,2],[4,0]])
            assert np.allclose(items[0]['snow_mm']+items[0]['rain_mm'],[[10,10],[10,0]])
            assert items[0]['temp'] is None
            # Both domains share the same run/lead fields; no extra download.
            old=mod._icon_eu_fields
            assert len(list(eu.iterate_steps(mod,None,run,[0,6,12],'alps',False)))==2
            assert mod._icon_eu_fields is old and len(old.memory)==3
        print('PASS: cached regional fields, six-hour precipitation differences, altitude snowfall fraction, no ground-snow calculation')


def test_tables_and_bundle():
    run=datetime(2026,12,8,0,tzinfo=timezone.utc)
    with TemporaryDirectory() as td,patch.dict(os.environ,{'SNOW_CACHE_DIR':td,'SNOW_REGION_CACHE':td+'/snapshots'}):
        old=tables.CACHE; tables.CACHE=Path(td)/'snapshots'; tables.DEM_REGISTRY.clear()
        try:
            windows=[(0,24),(24,48)]
            for area,extent,height in [('alps',(5.,16.8,43.6,49.),1500.),('full',(2.4,9.6,47.3,53.8),600.)]:
                w,e,s,n=extent
                x=np.linspace(w,e,301);y=np.linspace(s,n,272)
                dem=np.full((y.size,x.size),height)
                assert tables.register_dem(x,y,dem)
                for a,b in windows:
                    assert tables.capture_numeric_field(np.full(dem.shape,3.),x,y,area,run,a,b,'icon_eu')
            assert cache._validate_snapshots(tables.CACHE,'icon_eu',run,windows,('alps','full'))
            alpine=tables.build_summary(run); mid=tables.build_summary(run,area='full')
            assert alpine['models_found']['icon_eu']==2 and mid['models_found']['icon_eu']==2
            assert mid['totals']['icon_eu']['ardennes']['600']['range_cm']=='6'
            assert 'id="as-choice-icon_eu"' in tables.render_table_section(alpine)
            assert 'id="mid-as-choice-icon_eu"' in tables.render_table_section(mid)
            assert '#as-choice-icon_eu:checked' in tables.HTML_STYLES
        finally:
            tables.CACHE=old;tables.DEM_REGISTRY.clear()
        print('PASS: ICON-EU independent Alpine/middle-mountain numeric fields, totals and model switchers')


if __name__=='__main__':
    for test in (test_runs_and_windows,test_native,test_regional_cache_and_physics,test_tables_and_bundle): test()
    print('All ICON-EU offline tests passed.')
