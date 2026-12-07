"""Test cache correctness and GFS ground snow removal without network/GRIBs."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import ast
import json
import os
import shutil
import types
import numpy as np
from PIL import Image
import weather_cache as cache
import run_forecast as runner
from run_icon_d2 import rename_snow_maps

ROOT=Path(__file__).resolve().parent

def test_render_cache():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with TemporaryDirectory() as td,patch.dict(os.environ,{'SNOW_CACHE_DIR':td,'SNOW_MAP_FORMAT':'png'}):
        base=Path(td); target=base/'icon_d2_vorstgrens_alps_20261207_12z_f000.png'
        fig=plt.figure(figsize=(2,2),facecolor='#243141'); plt.plot([0,1],[0,1]);
        png=base/'reference.png'; fig.savefig(png,dpi=80)
        fig.savefig(target,dpi=80);plt.close(fig)
        assert np.array_equal(np.asarray(Image.open(png).convert('RGB')),np.asarray(Image.open(target).convert('RGB')))
        a=np.array([[1.,2.],[3.,np.nan]])
        key=cache.render_key(target,a,settings=(0,24))
        cache.save_render(target,key);target.unlink()
        assert cache.reuse_render(target,key)
        assert cache.render_key(target,a,settings=(0,48))!=key
        assert cache.render_key(target,a+1,settings=(0,24))!=key
        # Hybrid's hourly fields must always be rendered again.
        assert cache.render_key(base/'hybrid_alps.png',a) is None
        print('PASS: lossless PNG, exact pixel cache keys, changed window/field miss')

def test_bundle():
    run=datetime(2026,12,7,12,tzinfo=timezone.utc); windows=[(0,12),(12,36)]
    with TemporaryDirectory() as td,patch.dict(os.environ,{'SNOW_CACHE_DIR':td+'/cache','SNOW_REGION_CACHE':td+'/snapshots','SNOW_MAP_FORMAT':'png'}):
        base=Path(td); out=base/'maps'; out.mkdir(); snapshots=cache.snapshot_folder(); snapshots.mkdir()
        for a,b in windows:
            stem=f'gfs_sneeuwval_alps_{run:%Y%m%d_%H}z_f{a:03d}-{b:03d}'
            Image.fromarray(np.random.default_rng(a).integers(0,255,(25,30,3),dtype=np.uint8)).save(out/(stem+'.png'))
            np.savez_compressed(snapshots/(stem+'.npz'),a=np.array([1.,2.]))
            (snapshots/(stem+'.json')).write_text(json.dumps({'model':'gfs','run_utc':run.isoformat(),'start_utc':(run+timedelta(hours=a)).isoformat(),'end_utc':(run+timedelta(hours=b)).isoformat(),'statistics':{'r':{'1000':{'q25':1,'q75':2}}},'pixel_file':stem+'.npz'}))
        meta={'map_count':2,'model_runs_utc':{'GFS':run.isoformat()},'forecast_start_utc':run.isoformat(),'forecast_end_utc':(run+timedelta(hours=36)).isoformat(),'generated_utc':run.isoformat()}
        (out/'forecast_metadata.json').write_text(json.dumps(meta))
        cache.save_bundle('gfs',run,windows,out,2)
        shutil.rmtree(out);out.mkdir();cache.clear_snapshots('gfs')
        assert not cache.restore_bundle('gfs',run,[(6,12),(12,36)],out,2)
        assert not cache.restore_bundle('gfs',run+timedelta(hours=6),windows,out,2)
        assert cache.restore_bundle('gfs',run,windows,out,2)
        assert len(cache.map_files(out))==2 and len(cache.snapshot_files('gfs'))==4
        assert json.loads((out/'forecast_metadata.json').read_text())==meta
        shutil.rmtree(out);out.mkdir();cache.clear_snapshots('gfs')
        next((base/'cache'/'bundles'/'gfs'/'tables').glob('*.npz')).unlink()
        assert not cache.restore_bundle('gfs',run,windows,out,2)
        assert not cache.map_files(out)
        print('PASS: bundle restores maps AND numerical snapshots; changed run/window or missing data rejected')

def test_no_ground():
    # Execute the actual ECMWF main() with synthetic weather input, once
    # without GFS ground snow and once with the existing ECMWF settings.
    tree=ast.parse((ROOT/'SnowDays_ECMWF.py').read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    for make_ground in (False,True):
        recorded=[]; temp=[]; snowpack_calls=[]
        now=datetime.now(timezone.utc).replace(hour=0,minute=0,second=0,microsecond=0)
        class Session:
            headers={}
            def __enter__(self): return self
            def __exit__(self,*a): pass
        x=y=np.arange(2); land=np.ones((2,2),bool); snow=np.ones((2,2))
        windows=[(24*i,24*(i+1)) for i in range(7)]
        def iterate(session,run,steps,area,include_ground_temp=True):
            temp.append(include_ground_temp)
            for a,b in zip(steps[:-1],steps[1:]):
                yield {'a':a,'b':b,'xf':x,'yf':y,'land':land,'snow_cm':snow,'snow_mm':snow,'rain_mm':snow*0,'temp':snow*0 if include_ground_temp else None}
        def snowpack(swe,depth,*a):
            snowpack_calls.append(1);return swe+1,depth+1
        ns={'np':np,'datetime':datetime,'timezone':timezone,'requests':types.SimpleNamespace(Session=Session),'MODEL_LABEL':'GFS' if not make_ground else 'ECMWF','N_DAYS':7,'MAX_RUN_AGE_H':48,'AREAS_TO_MAKE':('alps',),'GROUND_AREAS':('alps',) if make_ground else (), 'AREA_LIMITS':{'alps':(0,1,0,1)},'STEP_HOURS':6,'SHOW_RAIN':False,'OUTPUT_DIR':'synthetic','newest_run':lambda *a:now,'day_windows':lambda *a:windows,'iterate_steps':iterate,'snowpack_step':snowpack,'plot_snowfall':lambda *a:recorded.append(a)}
        exec(compile(ast.Module(body=[main],type_ignores=[]),'science','exec'),ns);ns['main']()
        assert len(recorded)==(20 if make_ground else 13)
        assert sum(a[8] is None for a in recorded)==(7 if make_ground else 0)
        assert temp==[make_ground] and bool(snowpack_calls)==make_ground
    print('PASS: GFS 13 maps, no snowpack or ground-temperature calculation; ECMWF 20 unchanged')

def test_website_and_rename():
    with TemporaryDirectory() as td,patch.dict(os.environ,{'SNOW_MAP_FORMAT':'png','SNOW_REGION_CACHE':td+'/snapshots'}):
        root=Path(td); maps=root/'maps'; site=root/'site'; now=datetime.now(timezone.utc)
        run=now.replace(minute=0,second=0,microsecond=0);tag=run.strftime('%Y%m%d_%H')
        for m in runner.MODELS:
            d=maps/m;d.mkdir(parents=True)
            name=f'{m}_sneeuwval_alps_{tag}z_f000-024.png'
            Image.fromarray(np.random.default_rng(10).integers(0,255,(20,20,3),dtype=np.uint8)).save(d/name)
            (d/'forecast_metadata.json').write_text(json.dumps({'map_count':1,'model_runs_utc':{m:run.isoformat()},'generated_utc':run.isoformat()}))
        d=maps/'icon_d2'
        old=d/f'icon_d2_verse_sneeuw_alps_{tag}z_dag01.png'
        old.write_bytes((next(d.glob('*.png'))).read_bytes())
        (d/f'icon_d2_sneeuwval_alps_{tag}z_f000-024.png').unlink()
        rename_snow_maps(d,run,0,('alps',),[(0,24)])
        assert not old.exists() and len(cache.map_files(d))==1
        with patch.object(runner,'MAPS',maps),patch.object(runner,'SITE',site): assert runner.make_site()=='ok'
        assert len(list((site/'maps').rglob('*.png')))==4
        assert '.png?v=' in (site/'index.html').read_text()
        print('PASS: actual PNG filenames, ICON-D2 renaming, publishing and HTML')

def test_projected_relief():
    # Exercise the fast path using the actual dark_relief function with a
    # mock GeoAxes. Real Cartopy/ESRI rendering remains a live runner check.
    tree=ast.parse((ROOT/'map_style_reference.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='dark_relief')
    extent=(5.,16.8,43.6,49.); plate=object(); source=object(); calls=[]
    raster=np.ones((5,8,3),dtype=np.float64)*0.25
    class Axes:
        def get_extent(self,projection): return extent
        def imshow(self,array,**kwargs):
            calls.append(kwargs['transform'])
            return types.SimpleNamespace(get_array=lambda:array,get_extent=lambda:extent,origin='lower')
    ns={'np':np,'ccrs':types.SimpleNamespace(PlateCarree=lambda:plate),'_RELIEF_CACHE':{extent:(raster,extent,'lower')},'_PROJECTED_RELIEF_CACHE':{}}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'style','exec'),ns)
    with patch.dict(os.environ,{'SNOW_PROJECTED_RELIEF':'1'}):
        assert ns['dark_relief'](Axes(),types.SimpleNamespace(crs=source))
        assert ns['dark_relief'](Axes(),types.SimpleNamespace(crs=source))
    assert calls==[source,plate]
    print('PASS: projected relief fast path reuses the first projection')

if __name__=='__main__':
    for fn in (test_render_cache,test_bundle,test_no_ground,test_website_and_rename,test_projected_relief): fn()
    print('All optimization tests passed.')
