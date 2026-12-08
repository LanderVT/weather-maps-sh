"""Offline regression checks for the integration; no external model downloads.

The native remapping and GFS time-window helpers are exercised on synthetic
arrays. If ecCodes is not installed, a minimal import stub is used ONLY here;
real GRIB decoding requires the real ecCodes library in GitHub Actions.
"""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import ast
import importlib.util
import json
import sys
import types
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
if importlib.util.find_spec('eccodes') is None:
    sys.modules['eccodes']=types.ModuleType('eccodes')

import dwd_icon_native as dwd
import SnowDays_GFS as gfs
import run_forecast as runner
import alpine_snow_tables as tables
from weather_regions import REGION_EXTENTS, RESORTS


def test_native():
    run=datetime(2026,12,7,9,tzinfo=timezone.utc)
    assert dwd.field_url(run,48,'snow_gsp')[0].endswith('/p/SNOW_GSP/r/2026-12-07T09%3A00/s/PT048H00M.grib2')
    assert dwd.field_url(run,6,'t',850)[0].endswith('/p/T/lvt1/100/lv1/85000/r/2026-12-07T09%3A00/s/PT006H00M.grib2')
    assert np.allclose(dwd.coordinates_degrees(np.deg2rad([45,46]),'rad',True),[45,46])
    x,y=np.meshgrid(np.arange(7,7.25,.02),np.arange(46,46.25,.015))
    mask=(x-7+y-46)<.28
    grid=dwd.NativeGrid(x[mask],y[mask],'gridA')
    xx,yy,z=grid.remap(np.full(mask.sum(),12.0),'gridA')
    assert np.isfinite(z).any() and np.isnan(z).any() and np.all(z[np.isfinite(z)]==12)
    assert np.all(np.diff(xx)>0) and np.all(np.diff(yy)>0)
    try: grid.remap(np.ones(mask.sum()),'gridB')
    except ValueError: pass
    else: raise AssertionError('native grid mismatch not rejected')
    _,_,missing=grid.remap(np.full(mask.sum(),np.nan),'gridA')
    assert np.isnan(missing).all()
    print('PASS: DWD URLs, coordinates, remap, domain and missing-data mask')


def test_gfs():
    rows=[]
    for v in ('TMP','RH','HGT'):
        for lv in ('925','850','700'):
            rows.append(f'{len(rows)+1}:{100*len(rows)}:d=2026120700:{v}:{lv} mb:12 hour fcst:')
    rows.append(f'10:900:d=2026120700:APCP:surface:6-12 hour acc fcst:')
    rows.append(f'11:1000:d=2026120700:APCP:surface:0-12 hour acc fcst:')
    rows.append(f'12:1100:d=2026120700:TMP:2 m above ground:12 hour fcst:')
    text='\n'.join(rows)
    assert gfs._parse_index(text,12)
    assert not gfs._parse_index(text,18)
    assert not gfs._parse_index(text.replace('RH:925 mb','TMP:925 mb'),12)
    assert list(gfs.index_ranges(text,12))==[(i,i+99) for i in range(0,1100,100)]
    interval,total=gfs.interval_accumulations({(6,12):np.array([3.]),(0,12):np.array([9.])},12)
    assert interval[0]==3 and total[0]==9
    interval,total=gfs.interval_accumulations({(0,12):np.array([9.])},12)
    assert interval is None and total[0]==9
    try: gfs.interval_accumulations({(9,12):np.array([1.])},12)
    except ValueError: pass
    else: raise AssertionError('wrong APCP interval accepted')
    print('PASS: GFS index byte ranges and exact 6h precipitation selection')


def load_science_function(path,name,ns):
    tree=ast.parse(path.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
    return ns[name]


def test_shared_precip():
    """Both providers must produce equal snowfall when their input totals agree."""
    x=y=np.linspace(0,1,5); dem=np.full((5,5),1000.)
    def calc(kind):
        def read_step(step,box):
            # ECMWF total grows 2 -> 7 -> 10 mm. GFS intervals are 5 -> 3 mm.
            if kind=='ecmwf': fields={('tp','sfc'):np.full(dem.shape,{0:.002,6:.007,12:.010}[step])}
            else: fields={('tp','sfc'):None,('interval_tp_mm','sfc'):None if step==0 else np.full(dem.shape,{6:5.,12:3.}[step])}
            return x,y,fields
        ns={'np':np,'AREA_LIMITS':{'alps':(0,1,0,1)},'GRID_STEP':{'alps':.25},'DEM_ZOOM':{'alps':9},
            'STEP_HOURS':6,'MODEL_LABEL':kind,'SNOW_BAND_M':200.,'VARIABLE_DENSITY':False,'SNOW_CM_PER_MM':1.,
            'load_dem':lambda *a:(x,y,dem),'precip_factor':lambda *a:np.ones_like(dem),
            'download_step':lambda session,run,lead:lead,'read_step':read_step,
            'snow_limit':lambda f:np.zeros_like(dem),'pixel_temperature':lambda *a:np.full(dem.shape,-5.),
            'to_fine':lambda x,y,z,xf,yf:z}
        fn=load_science_function(ROOT/'SnowDays_ECMWF.py','iterate_steps',ns)
        return list(fn(None,None,[0,6,12],'alps'))
    e,g=calc('ecmwf'),calc('gfs')
    for i,expected in enumerate((5.,3.)):
        assert np.allclose(e[i]['snow_mm'],expected) and np.allclose(g[i]['snow_mm'],expected)
        assert np.allclose(e[i]['snow_cm'],g[i]['snow_cm'])
        assert np.allclose(e[i]['rain_mm'],0.)
    print('PASS: ECMWF cumulative metres and GFS 6h millimetres give identical snow physics')


def test_lowland_snow_limit():
    ns={'np':np,'PL_LEVELS':('925','850','700'),'SNOW_TW':1.3,'TW_LAPSE':.005,
        'wet_bulb':lambda t,rh:t}
    snow_limit=load_science_function(ROOT/'SnowDays_ECMWF.py','snow_limit',ns)
    fields={}
    for lv,h,t in [('925',750,-5),('850',1500,-10),('700',3000,-15)]:
        fields['gh',lv]=np.array([[h]],dtype=float)
        fields['t',lv]=np.array([[273.15+t]],dtype=float)
        fields['r',lv]=np.array([[100.]],dtype=float)
    assert snow_limit(fields)[0,0]==0.0
    assert snow_limit(fields,-2000.)[0,0]<-200
    print('PASS: lowland snowline can be below sea level; Alpine default unchanged')


def test_zooms():
    # Extract only the adapter function. The map renderer is a spy rather
    # than requiring Cartopy or geographic tiles for this offline test.
    calls=[]
    ns={'np':np,'REGION_EXTENTS':REGION_EXTENTS,'configure':lambda mod:None,
        'terrain_for_display':lambda *a:None,
        'render_snowdays':lambda lib,data,x,y,extent,area,*a,**kw:calls.append((area,data.copy(),x.copy(),y.copy(),kw['terrain']))}
    fn=load_science_function(ROOT/'snow_dark_adapter.py','install_snowdays',ns)
    m=types.SimpleNamespace(); terrain_fn=fn(m,render_areas=('alps','alps_west','alps_east','full'))
    x=np.arange(5.,16.801,.1); y=np.arange(43.6,49.001,.1)
    X,Y=np.meshgrid(x,y); z=X+Y; terrain_fn(x,y,z*10)
    m.plot_snowfall(z,x,y,REGION_EXTENTS['alps'],'alps',None,0,24,0.,False)
    assert [a for a,*_ in calls]==['alps','alps_west','alps_east']
    for area,field,xx,yy,terrain in calls:
        assert np.allclose(field,xx[None,:]+yy[:,None])
        assert np.allclose(terrain,field*10)
    assert all(REGION_EXTENTS['alps'][0]<=REGION_EXTENTS[a][0]<REGION_EXTENTS[a][1]<=REGION_EXTENTS['alps'][1] for a in ('alps_west','alps_east'))
    assert 'Winterberg' in {r[0] for r in RESORTS['full']}
    print('PASS: same numerical Alpine data in west/east zooms; terrain alignment')


def test_site():
    with TemporaryDirectory() as folder:
        root=Path(folder);maps=root/'maps';site=root/'site'; cache=root/'cache'
        now=datetime.now(timezone.utc).replace(hour=0,minute=0,second=0,microsecond=0)
        tag=now.strftime('%Y%m%d_%H')
        with patch.object(runner,'MAPS',maps),patch.object(runner,'SITE',site),patch.object(tables,'CACHE',cache):
            for model in runner.MODELS:
                dest=maps/model;dest.mkdir(parents=True)
                areas=list(REGION_EXTENTS) if model=='ecmwf' else ['alps']
                for area in areas:
                    Image.new('RGB',(50,50),(5,10,20)).save(dest/f'{model}_sneeuwval_{area}_{tag}z_f000-024.png')
                (dest/'forecast_metadata.json').write_text(json.dumps({'map_count':len(areas),'areas':areas,'days':7,'model_runs_utc':{model:now.isoformat()}}))
            assert runner.make_site()=='ok'
            x,y=np.linspace(5,16.8,150),np.linspace(43.6,49,90);X,Y=np.meshgrid(x,y)
            dem=1500+0*X;tables.DEM_REGISTRY.clear()
            assert tables.register_dem(x,y,dem)
            assert tables.capture_numeric_field(np.full(dem.shape,20.),x,y,'alps',now,0,24,'gfs')
            summary=tables.build_summary(now)
            assert summary['models_found']['gfs']>0
            assert tables.publish_site(summary,site)==16
            html=(site/'index.html').read_text()
            assert 'id="tab-gfs"' in html and 'id="tab-tables"' in html and 'id="as-choice-gfs"' in html
            assert 'value="alps_west"' in html and 'value="alps_east"' in html and 'value="full"' in html
            assert "['hybrid','ecmwf','icon_d2','gfs','icon_eu','tables']" in html
            assert 'webcam' not in html.lower()
            assert len(list((site/'maps').rglob('*.png')))==8
            assert json.loads((site/'status.json').read_text())['models']['gfs']['status']=='ok'
            tables.DEM_REGISTRY.clear()
    print('PASS: website, four map regions, GFS, regional tables and camera removal')

if __name__=='__main__':
    for test in (test_native,test_gfs,test_shared_precip,test_lowland_snow_limit,test_zooms,test_site): test()
    print('All offline integration tests passed.')
