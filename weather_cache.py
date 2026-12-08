"""Bounded, optional build cache for Sneeuwhoogte (never published to Pages).

Cache hits require the exact model run, forecast windows and code/settings.
The map cache additionally hashes the actual numerical field and terrain.
Without SNOW_CACHE_DIR the same scripts work without persistent caching.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

ROOT = Path(__file__).resolve().parent


def cache_root():
    value = os.environ.get('SNOW_CACHE_DIR')
    return Path(value).resolve() if value else None


def map_suffix():
    fmt = os.environ.get('SNOW_MAP_FORMAT', 'png').lower()
    if fmt not in ('png', 'webp'):
        raise ValueError('SNOW_MAP_FORMAT must be png or webp')
    return '.' + fmt


def map_path(path):
    return Path(path).with_suffix(map_suffix())


def map_files(folder):
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in ('.png', '.webp')) if Path(folder).is_dir() else []


def webp_options():
    return {'lossless': os.environ.get('SNOW_WEBP_LOSSLESS', '1') != '0',
            'quality': int(os.environ.get('SNOW_WEBP_QUALITY', '92')),
            'method': int(os.environ.get('SNOW_WEBP_METHOD', '3'))}


@lru_cache(maxsize=1)
def fingerprint():
    """Invalidate results on physics, style, logo, settings or library changes."""
    from importlib.metadata import version, PackageNotFoundError
    h = hashlib.sha256()
    for p in sorted(ROOT.glob('*.py')) + [ROOT/'logo-sneeuwhoogte.png']:
        if p.is_file():
            h.update(p.name.encode()); h.update(p.read_bytes())
    for k, v in sorted(os.environ.items()):
        if k.startswith(('SNOW_', 'ECMWF_', 'GFS_', 'ICON_D2_', 'ICON_EU_', 'HYBRID_')) and k not in ('SNOW_CACHE_DIR','SNOW_REGION_CACHE') and not k.endswith('_OUTPUT_DIR'):
            h.update(f'{k}={v}\n'.encode())
    for pkg in ('numpy','scipy','matplotlib','cartopy','pillow','eccodes'):
        try: h.update(f'{pkg}={version(pkg)}\n'.encode())
        except PackageNotFoundError: pass
    return h.hexdigest()


def _link_or_copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


def _valid_image(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            # Never accept a mislabeled/truncated image from a partial cache.
            if im.format != ('WEBP' if path.suffix == '.webp' else 'PNG'):
                return False
            im.verify()
        return path.stat().st_size > 100
    except (OSError, ValueError, SyntaxError):
        return False


def render_key(path, *arrays, settings=()):
    """Hash the actual values, not only the filename (including NaNs/masks)."""
    root = cache_root()
    if root is None or Path(path).name.startswith('hybrid_'):
        return None
    import numpy as np
    h = hashlib.sha256(f'{fingerprint()}:{Path(path).name}:{settings!r}'.encode())
    for value in arrays:
        if value is None:
            h.update(b'None'); continue
        a = np.ma.asarray(value, dtype=np.float64).filled(np.nan)
        a = np.ascontiguousarray(a, dtype='<f8')
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return root/'rendered'/h.hexdigest()[:2]/(h.hexdigest()+Path(path).suffix)


def reuse_render(path, key):
    path = Path(path)
    if key is None or not key.is_file(): return False
    try:
        if not _valid_image(key):
            key.unlink(missing_ok=True); return False
        _link_or_copy(key, path)
        # Update access time via mtime for bounded cache pruning.
        os.utime(key, None)
        print(f'MAP CACHE HIT: {path.name}', flush=True)
        return True
    except OSError as exc:
        print(f'::warning::Map cache miss ({exc})', flush=True)
        return False


def save_render(path, key):
    if key is None: return
    try:
        if not key.exists(): _link_or_copy(Path(path), key)
        os.utime(key, None)
    except OSError as exc:
        print(f'::warning::Could not save map cache: {exc}', flush=True)


def snapshot_folder():
    return Path(os.environ.get('SNOW_REGION_CACHE', str(ROOT/'_regional_snow_snapshots')))


def snapshot_files(model, folder=None):
    folder = Path(folder) if folder is not None else snapshot_folder()
    return sorted(p for p in folder.glob(f'{model}_*') if p.suffix in ('.json','.npz') and not p.name.endswith('.writing.npz'))


def clear_snapshots(model):
    for p in snapshot_files(model): p.unlink(missing_ok=True)


def bundle_key(model, run, windows):
    return hashlib.sha256(json.dumps([fingerprint(),model,run.isoformat(),list(windows)], sort_keys=True).encode()).hexdigest()


def _bundle_path(model):
    root = cache_root()
    return None if root is None else root/'bundles'/model


def _validate_snapshots(folder, model, run, windows, require):
    """A cache hit must restore the numerical table inputs, not just images."""
    rows = set()
    by_area = set()
    for p in snapshot_files(model, folder):
        if p.suffix != '.json': continue
        row = json.loads(p.read_text())
        if row.get('model') != model or row.get('run_utc') != run.isoformat(): return False
        interval = (datetime.fromisoformat(row['start_utc']), datetime.fromisoformat(row['end_utc']))
        rows.add(interval)
        area = row.get('area', 'full' if '_full_' in p.name else 'alps')
        by_area.add((area, *interval))
        pixel_file = row.get('pixel_file')
        if not row.get('statistics') or not pixel_file or Path(pixel_file).name != pixel_file or not (folder/pixel_file).is_file():
            return False
    required = {(run+timedelta(hours=a),run+timedelta(hours=b)) for a,b in windows}
    # Standalone ECMWF/GFS require separate daily numeric snapshots of EVERY
    # calculated base domain. One complete Alpine series cannot substitute for
    # a missing middle-mountain series. Keep old bool API for other callers.
    if isinstance(require, (tuple, list, set)):
        return by_area == {(area, *interval) for area in require for interval in required}
    return rows == required if require else rows.issubset(required)


def restore_bundle(model, run, windows, out, expected, require_tables=True):
    """Reuse only a verified complete bundle for the *currently selected* run."""
    folder = _bundle_path(model)
    if folder is None or not folder.is_dir(): return False
    out = Path(out)
    try:
        info = json.loads((folder/'bundle.json').read_text())
        if info['key'] != bundle_key(model,run,windows): return False
        files = map_files(folder/'maps')
        meta = json.loads((folder/'maps'/'forecast_metadata.json').read_text())
        if len(files) != expected or meta['map_count'] != expected: return False
        if meta.get('model_runs_utc',{}).get(model.upper()) != run.isoformat(): return False
        if datetime.fromisoformat(meta['forecast_start_utc']) != run+timedelta(hours=windows[0][0]): return False
        if datetime.fromisoformat(meta['forecast_end_utc']) != run+timedelta(hours=windows[-1][1]): return False
        if not all(p.suffix == map_suffix() and _valid_image(p) for p in files): return False
        if not _validate_snapshots(folder/'tables', model, run, windows, require_tables): return False
        if map_files(out): return False
        for p in files: _link_or_copy(p,out/p.name)
        shutil.copy2(folder/'maps'/'forecast_metadata.json',out/'forecast_metadata.json')
        clear_snapshots(model)
        for p in snapshot_files(model,folder/'tables'): _link_or_copy(p,snapshot_folder()/p.name)
        print(f'{model.upper()} CACHE HIT: {len(files)} kaarten + regionale numerieke data, zelfde run en vensters',flush=True)
        return True
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f'::warning::Invalid {model} bundle: {exc}',flush=True)
        for p in map_files(out): p.unlink(missing_ok=True)
        (out/'forecast_metadata.json').unlink(missing_ok=True)
        clear_snapshots(model)
        return False


def save_bundle(model,run,windows,out,expected,require_tables=True):
    folder = _bundle_path(model)
    if folder is None: return
    out = Path(out)
    stage = None
    try:
        files = map_files(out)
        if len(files) != expected or not _validate_snapshots(snapshot_folder(),model,run,windows,require_tables):
            print(f'{model.upper()} bundle not cached: incomplete maps or numerical table inputs',flush=True)
            return
        folder.parent.mkdir(parents=True,exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=model+'-',dir=folder.parent))
        (stage/'maps').mkdir(); (stage/'tables').mkdir()
        for p in files: _link_or_copy(p,stage/'maps'/p.name)
        shutil.copy2(out/'forecast_metadata.json',stage/'maps'/'forecast_metadata.json')
        for p in snapshot_files(model): _link_or_copy(p,stage/'tables'/p.name)
        (stage/'bundle.json').write_text(json.dumps({'key':bundle_key(model,run,windows)}))
        if folder.exists(): shutil.rmtree(folder)
        stage.rename(folder)
        print(f'{model.upper()} bundle cached: {len(files)} maps',flush=True)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f'::warning::Could not save {model} bundle: {exc}',flush=True)
    finally:
        if stage is not None and stage.exists(): shutil.rmtree(stage,ignore_errors=True)


def prune():
    """Bound rolling caches; keep static tiles/DEMs, never upload temp files."""
    root = cache_root()
    if root is None: return
    data = root/'data'; now = datetime.now(timezone.utc)
    files = []
    for p in data.glob('*'):
        if not p.is_file(): continue
        if p.name.endswith(('.part','.tmp')):
            p.unlink(missing_ok=True); continue
        if p.suffix not in ('.grib2','.grib','.bz2','.nc') and not (p.suffix=='.npz' and p.name.startswith('icon-eu-subset_')): continue
        if p.name.startswith(('horizontal_constants','arome_001_constant')): continue
        # Common forecast filenames carry YYYYMMDDHH. For other filenames,
        # use mtime solely for eviction, never for model selection.
        match = re.search(r'(?<!\d)(20\d{8})(?!\d)',p.name)
        try:
            stamp = datetime.strptime(match.group(1),'%Y%m%d%H').replace(tzinfo=timezone.utc) if match else datetime.fromtimestamp(p.stat().st_mtime,timezone.utc)
        except ValueError:
            stamp = datetime.fromtimestamp(p.stat().st_mtime,timezone.utc)
        if now-stamp > timedelta(hours=30): p.unlink(missing_ok=True)
        else: files.append(p)
    cap = int(float(os.environ.get('SNOW_DATA_CACHE_MB','1000'))*1_000_000)
    total = sum(p.stat().st_size for p in files)
    # Keep global/DWD inputs preferentially; AROME-AT chunks often shift.
    for p in sorted(files,key=lambda p:(p.name.startswith(('ecmwf_','gfs_subset_','icon-d2-native_','icon-eu-subset_','icon-eu-native_')),p.stat().st_mtime)):
        if total <= cap: break
        total -= p.stat().st_size; p.unlink(missing_ok=True)
    rendered = list((root/'rendered').rglob('*.webp'))+list((root/'rendered').rglob('*.png'))
    render_cap=int(float(os.environ.get('SNOW_RENDER_CACHE_MB','500'))*1_000_000)
    total_render=sum(p.stat().st_size for p in rendered)
    for p in sorted(rendered,key=lambda p:p.stat().st_mtime):
        if total_render <= render_cap: break
        total_render-=p.stat().st_size; p.unlink(missing_ok=True)
    print(f'CACHE SIZE: model downloads {total/1e6:.1f} MB; rendered maps {total_render/1e6:.1f} MB (plus latest model bundles and static terrain)',flush=True)


if __name__ == '__main__':
    prune()
