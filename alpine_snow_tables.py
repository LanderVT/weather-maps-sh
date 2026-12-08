"""Regional Alpine snowfall tables for the SneeuwhoogteNL GitHub Pages site.

The optional matplotlib capture hook records numerical snowfall fields *during*
existing map rendering. This avoids OCR / inferring values from map colours and
avoids downloading GRIB files a second time. Post-processing builds a standalone
JSON data file plus interactive height selection (1000-3000 m) and model-specific
P25-P75 ranges. Period totals use summed grid pixels where available.

Model fields and elevations must be aligned. If this cannot be demonstrated,
we publish missing data, never guessed numerical snowfall.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone, time as clocktime
from functools import lru_cache
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import inspect
import functools
import hashlib
import types
import json
import math
import os
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.getenv("SNOW_REGION_CACHE", str(ROOT / "_regional_snow_snapshots")))
SITE = ROOT / "site"
LOCAL_TZ = ZoneInfo("Europe/Brussels")
ALTITUDES = (1000, 1500, 2000, 2500, 3000)
ALT_HALF_WIDTH = 100.0  # m
MIN_PIXELS = 15
DEM_REGISTRY = []  # DEMs already loaded by the original model process.

# Approximate *mountain subregions*, intentionally not administrative borders.
# Geographic polygon coordinates in WGS84 lon/lat. They can be refined later
# without changing the capture / publishing infrastructure.
REGIONS = (
    ("n_fr", "Noord-Franse Alpen", ((5.60,45.30),(6.28,45.27),(7.11,45.75),(6.95,46.48),(6.22,46.50),(5.65,45.95))),
    ("s_fr", "Zuid-Franse Alpen", ((5.55,43.58),(6.50,43.60),(7.43,44.02),(7.32,45.35),(6.55,45.40),(5.50,44.65))),
    ("valais", "Wallis / Valais", ((6.75,45.86),(7.80,45.82),(8.55,46.23),(8.34,46.71),(7.14,46.59),(6.60,46.20))),
    # Bern/central polygons have approximate outer bounds. The shared area is
    # assigned by region_pixel_mask() using the Haslital/Engelberg dividing line.
    ("bern", "Berner Oberland", ((7.00,46.35),(8.37,46.35),(8.55,46.85),(7.92,47.04),(7.12,46.96))),
    # Central Swiss Alps NORTH of the main Alpine watershed: Uri, Engelberg/Titlis,
    # Schwyz and Glarus. Southern exposure of the Gotthard side is handled by Ticino.
    ("central_ch", "Centraal-Zwitserland (noordflank)", ((8.02,46.58),(8.46,46.55),(8.82,46.59),(9.15,46.69),(9.30,47.18),(8.63,47.30),(8.07,47.02))),
    # Southern Swiss Alps around upper Ticino, Leventina, Blenio, Verzasca and
    # Maggia valleys. Approximate climatic polygon, NOT an exact canton boundary.
    ("ticino", "Ticino / Tessin (zuidflank)", ((8.38,46.42),(8.51,46.54),(8.76,46.61),(9.02,46.55),(9.25,46.41),(9.36,46.24),(9.30,46.05),(9.14,45.82),(8.91,45.82),(8.76,45.95),(8.65,46.13),(8.45,46.25))),
    ("graubunden", "Graubünden", ((8.77,46.17),(10.56,46.11),(10.70,46.87),(9.88,47.20),(8.91,47.10))),
    ("aosta", "Aostadal / Piemonte", ((6.65,44.71),(7.85,44.73),(8.43,45.55),(8.06,46.09),(7.00,46.01))),
    ("lombardy", "Lombardische Alpen", ((8.36,45.78),(9.25,45.76),(10.69,46.08),(10.45,46.60),(9.29,46.69),(8.49,46.27))),
    ("vorarlberg", "Vorarlberg / Arlberg", ((9.46,46.94),(10.54,46.81),(10.63,47.25),(10.10,47.64),(9.49,47.59))),
    ("n_tyrol", "Noord-Tirol", ((10.52,46.80),(12.12,46.81),(12.36,47.23),(11.75,47.63),(10.55,47.63))),
    ("e_tyrol", "Oost-Tirol / Karinthië", ((12.16,46.35),(14.48,46.30),(14.81,46.87),(13.96,47.24),(12.20,47.13))),
    ("salzburg", "Salzburgerland / Steiermark", ((12.55,47.08),(15.65,47.01),(15.82,47.72),(14.03,47.90),(12.67,47.66))),
    ("s_tyrol", "Zuid-Tirol / Ortler", ((10.22,46.18),(11.24,46.19),(11.26,46.91),(10.24,46.90))),
    ("dolomites", "Dolomieten", ((11.15,46.23),(12.64,46.23),(12.79,46.68),(12.12,46.96),(11.22,46.83))),
    ("julian", "Julische Alpen", ((13.28,46.10),(14.36,46.12),(14.30,46.72),(13.37,46.75))),
)
# Approximate physiographic areas (lon, lat), not administrative borders.
# All are covered by the existing ECMWF/GFS full map, so no extra model data
# or terrain downloads are required.
MID_ALTITUDES = (400, 600, 800, 1000, 1200, 1400)
MID_REGIONS = (
    ("ardennes", "Ardennen / Hoge Venen", ((4.35,49.67),(4.77,49.60),(5.58,49.69),(6.05,49.91),(6.37,50.30),(6.33,50.61),(5.92,50.66),(5.41,50.42),(4.91,50.24),(4.39,50.10))),
    ("sauerland", "Sauerland", ((7.55,50.95),(8.06,50.83),(8.64,50.83),(9.05,51.15),(8.89,51.50),(8.29,51.53),(7.68,51.38))),
    ("vosges", "Vogezen", ((6.65,47.63),(7.01,47.65),(7.30,47.88),(7.42,48.45),(7.57,48.86),(7.52,49.08),(7.12,49.04),(6.93,48.76),(6.44,48.32),(6.35,47.99))),
    ("black_forest", "Zwarte Woud", ((7.64,47.53),(8.17,47.53),(8.56,47.80),(8.65,48.33),(8.59,48.80),(8.39,49.04),(8.14,48.92),(7.99,48.43),(7.68,48.00))),
)
MID_MODELS = {"ecmwf": "ECMWF", "gfs": "GFS", "icon_eu": "ICON-EU"}
REGION_POLYGONS = {region_id: polygon for region_id, _name, polygon in REGIONS + MID_REGIONS}
MODEL_LABELS = {"hybrid": "Hybrid", "icon_d2": "ICON-D2", "ecmwf": "ECMWF", "gfs": "GFS", "icon_eu": "ICON-EU"}
MODEL_MAX_DISPLAY_DAYS = {"hybrid": 3, "icon_d2": 3, "ecmwf": 7, "gfs": 7, "icon_eu": 5}
NAME_PATTERN = re.compile(
    r"_(alps|full)_(\d{8})_(\d{2})z_f(\d{3})-(\d{3})", re.I
)
DEM_PATTERN = re.compile(
    r"dem_z\d+_([-\d.]+)_([-\d.]+)_([-\d.]+)_([-\d.]+)_([-\d.]+)\.npy$"
)


def point_inside_polygon(x: np.ndarray, y: np.ndarray, poly: tuple) -> np.ndarray:
    """Vectorized even/odd test. Includes neither a large shapely dependency nor a CRS change."""
    inside = np.zeros(np.broadcast_shapes(x.shape, y.shape), dtype=bool)
    x0, y0 = poly[-1]
    for x1, y1 in poly:
        if y0 != y1:
            cross = ((y0 > y) != (y1 > y)) & (
                x < (x1 - x0) * (y - y0) / (y1 - y0) + x0
            )
            inside ^= cross
        x0, y0 = x1, y1
    return inside


def region_pixel_mask(x, y, region_id, polygon):
    """Assign grid cells to non-overlapping Swiss snow regions.

    The climate-zone outlines are approximate, not canton borders. Ticino has
    priority over all neighbouring regions, as in previous versions. The shared
    area of Berner Oberland and Central Switzerland is divided by a gently
    sloping west/east boundary near the Haslital - Engelberg transition:
    Meiringen, Hasliberg and Grimsel remain Bernese; Engelberg/Titlis and
    Susten remain Central Swiss. A grid cell can never belong to both.

    All other regions retain their v11 definitions. This affects only the
    regional statistics, never the numerical forecasts or map rendering.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    result = point_inside_polygon(x, y, polygon)

    if region_id in ("bern", "central_ch"):
        other = "central_ch" if region_id == "bern" else "bern"
        shared = result & point_inside_polygon(x, y, REGION_POLYGONS[other])
        # Approximate dividing line: 8.38 E at 46.55 N, trending gently
        # westwards northward. It is applied ONLY to pixels in BOTH polygons.
        divide_lon = 8.38 - 0.17 * (y - 46.55)
        if region_id == "bern":
            result &= ~(shared & (x >= divide_lon))
        else:
            result &= ~(shared & (x < divide_lon))

    if region_id != "ticino" and region_id not in {r[0] for r in MID_REGIONS}:
        result &= ~point_inside_polygon(x, y, REGION_POLYGONS["ticino"])
    return result


def _coordinates(x, y, shape):
    ny, nx = shape
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim == 1 and y.ndim == 1:
        if x.size == nx + 1: x = (x[:-1] + x[1:]) / 2
        if y.size == ny + 1: y = (y[:-1] + y[1:]) / 2
        if x.size != nx or y.size != ny: return None
        xx, yy = np.broadcast_arrays(x[None, :], y[:, None])
    elif x.ndim == 2 and y.ndim == 2:
        if x.shape == (ny + 1, nx + 1) and y.shape == x.shape:
            x = (x[:-1, :-1] + x[1:, 1:]) / 2
            y = (y[:-1, :-1] + y[1:, 1:]) / 2
        if x.shape != shape or y.shape != shape: return None
        xx, yy = x, y
    else:
        return None
    if not (np.isfinite(xx).all() and np.isfinite(yy).all()): return None
    if min(np.min(xx), np.min(yy)) < -180 or max(np.max(xx), np.max(yy)) > 180:
        return None
    if not (2.0 < np.nanmean(xx) < 18.0 and 43.0 < np.nanmean(yy) < 54.0):
        return None
    return xx, yy


def _dem_candidates(home: Path):
    # The science scripts use ~/Documents/SneeuwhoogteNL/data/dem_*.npy.
    root = home / "Documents" / "SneeuwhoogteNL" / "data"
    if not root.is_dir():
        return []
    return list(root.glob("dem*.npy")) + list(root.glob("**/dem*.npy"))


@lru_cache(maxsize=16)
def _load_dem(path: str):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def register_dem(x, y, dem):
    """Register the *actual* DEM used by the model (avoids filename/path guesses)."""
    try:
        elev = np.asanyarray(dem)
        if elev.ndim != 2:
            return False
        coords = _coordinates(x, y, elev.shape)
        if coords is None:
            return False
        xx, yy = coords
        # Two DEM grids are sufficient because each model runs separately.
        DEM_REGISTRY[:] = [(elev, xx, yy)] + DEM_REGISTRY[:1]
        print(f"Alpen tabel: DEM geregistreerd {elev.shape}", flush=True)
        return True
    except Exception as exc:
        print(f"::warning::DEM registratie overgeslagen: {exc}", flush=True)
        return False


def find_matching_dem(shape, xx, yy):
    """Prefer the live model DEM; then fall back to the on-disk DEM cache."""
    for dem, dem_xx, dem_yy in DEM_REGISTRY:
        if dem.shape != shape:
            continue
        if (np.allclose([float(np.min(xx)), float(np.max(xx)), float(np.min(yy)), float(np.max(yy))],
                        [float(np.min(dem_xx)), float(np.max(dem_xx)), float(np.min(dem_yy)), float(np.max(dem_yy))],
                        rtol=0, atol=0.02)):
            return dem
    candidates = []
    for path in _dem_candidates(Path.home()):
        match = DEM_PATTERN.search(path.name)
        if not match:
            continue
        step, west, east, south, north = (float(k) for k in match.groups())
        # Avoid loading the wrong regional DEM even if dimensions match.
        if not (abs(float(np.min(xx)) - west) < step * 2.5 and
                abs(float(np.max(xx)) - east) < step * 2.5 and
                abs(float(np.min(yy)) - south) < step * 2.5 and
                abs(float(np.max(yy)) - north) < step * 2.5):
            continue
        candidates.append(path)
    for path in candidates:
        try:
            dem = _load_dem(str(path))
            if dem.shape == shape:
                return dem
        except (OSError, ValueError):
            continue
    return None


def _model_from_filename(name: str) -> str | None:
    lower = name.lower()
    for prefix, model in (("hybrid_", "hybrid"), ("ecmwf_", "ecmwf"),
                          ("icon_d2_", "icon_d2"), ("gfs_", "gfs"), ("icon_eu_", "icon_eu")):
        if lower.startswith(prefix):
            return model
    return None


def select_snow_layer(fig):
    """Pick the numerical snowfall contour/pixel mesh, not the relief image."""
    candidates = getattr(fig, "_snow_region_layers", ())
    best = None
    best_score = -1e9
    for layer in candidates:
        values = layer["z"]
        if values.ndim != 2 or min(values.shape) < 80:
            continue
        coordinates = _coordinates(layer["x"], layer["y"], values.shape)
        if coordinates is None:
            continue
        xx, yy = coordinates
        # Negative relief/shading values are not snowfall.
        numeric = np.asarray(np.ma.filled(values, np.nan), dtype=np.float32)
        if not np.isfinite(numeric).any():
            continue
        level_array = layer.get("levels")
        bonus = 0
        if level_array is not None:
            try:
                levels = np.asarray(level_array, dtype=float)
                if levels.size >= 8 and levels.min() <= 1 and levels.max() >= 100:
                    bonus = 100
            except (TypeError, ValueError):
                pass
        score = bonus + np.log1p(values.size) + float(layer.get("zorder", 0)) / 100
        if score > best_score:
            best = (numeric, xx, yy)
            best_score = score
    return best


def capture_figure(fig, output):
    """Called *before* saving, where the original model arrays still exist."""
    path = Path(str(output))
    name = path.name.lower()
    if (not name.endswith((".png", ".webp")) or "_sneeuwval" not in name or
            ("_alps_" not in name and "_full_" not in name) or "cumulatief" in name):
        return False
    # Direct plot_snowfall hook can run before matplotlib's savefig hook;
    # never recapture or overwrite the same model interval.
    if (CACHE / (path.stem + ".json")).exists():
        return True
    model = _model_from_filename(name)
    match = NAME_PATTERN.search(name)
    if model is None or match is None:
        print("Alpen tabel: onherkend bestandsformaat:", path.name, flush=True)
        return False
    area = match.group(1).lower()
    if area == 'full' and model not in MID_MODELS:
        return False
    regions = MID_REGIONS if area == 'full' else REGIONS
    altitudes = MID_ALTITUDES if area == 'full' else ALTITUDES
    selected = select_snow_layer(fig)
    if selected is None:
        print("Alpen tabel: geen bruikbaar numeriek sneeuwveld:", path.name, flush=True)
        return False
    data, xx, yy = selected
    dem = find_matching_dem(data.shape, xx, yy)
    if dem is None:
        print("Alpen tabel: geen passende DEM gevonden:", path.name, flush=True)
        return False
    # Missing model cells are not zero snowfall: keep their mask.
    valid_data = np.isfinite(data)
    values = np.where(valid_data, np.maximum(data, 0), np.nan)
    result = {}
    pixel_arrays = {}
    for region_id, _label, polygon in regions:
        # Limit computation to each region's geographic bounding box first.
        west, east = min(p[0] for p in polygon), max(p[0] for p in polygon)
        south, north = min(p[1] for p in polygon), max(p[1] for p in polygon)
        coarse = ((xx >= west) & (xx <= east) & (yy >= south) & (yy <= north))
        if not np.any(coarse):
            continue
        index = np.where(coarse)
        ri, ci = index[0], index[1]
        submask = region_pixel_mask(xx[ri, ci], yy[ri, ci], region_id, polygon)
        region_values = {}
        for alt in altitudes:
            mask = (submask & np.isfinite(dem[ri, ci]) &
                    valid_data[ri,ci] &
                    (np.abs(dem[ri, ci] - alt) <= ALT_HALF_WIDTH))
            if int(np.count_nonzero(mask)) < MIN_PIXELS:
                continue
            selected_values = values[ri[mask], ci[mask]]
            q25, q50, q75 = np.percentile(selected_values, (25, 50, 75))
            region_values[str(alt)] = {
                "q25": round(float(q25), 2),
                "median": round(float(q50), 2),
                "q75": round(float(q75), 2),
                "pixels": int(selected_values.size),
            }
            flat_index = np.ravel_multi_index((ri[mask], ci[mask]), values.shape)
            pixel_arrays[f"{region_id}_{alt}_idx"] = flat_index.astype(np.int32)
            pixel_arrays[f"{region_id}_{alt}_cm"] = selected_values.astype(np.float32)
        if region_values:
            result[region_id] = region_values
    area, ymd, hh, lead_a, lead_b = match.groups()
    run = datetime.strptime(ymd + hh, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    start = run + timedelta(hours=int(lead_a))
    end = run + timedelta(hours=int(lead_b))
    if end <= start:
        return False
    # Save aligned per-pixel values, not merely daily percentiles. We can then
    # calculate spatial P25/P75 AFTER cumulating the forecast on every pixel.
    # These NPZ sidecars are ephemeral runner files, never copied to Pages.
    pixel_file = None
    grid_id = None
    if pixel_arrays:
        try:
            digest = hashlib.blake2b(digest_size=16)
            digest.update(np.asarray(values.shape, dtype='<i4').tobytes())
            for array in (xx, yy, dem):
                aligned = np.nan_to_num(np.asarray(array, dtype='<f4'),
                                        nan=-9999.0, posinf=9999.0, neginf=-9999.0)
                digest.update(np.ascontiguousarray(aligned).tobytes())
            grid_id = digest.hexdigest()
            CACHE.mkdir(parents=True, exist_ok=True)
            pixel_file = path.stem + '.npz'
            temp_pixels = CACHE / (path.stem + '.writing.npz')
            np.savez_compressed(temp_pixels, **pixel_arrays)
            temp_pixels.replace(CACHE / pixel_file)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f'::warning::Per-pixel sneeuwvelden niet opgeslagen: {exc}', flush=True)
            pixel_file = None
            grid_id = None
    payload = {
        "pixel_file": pixel_file,
        "grid_id": grid_id,
        "model": model,
        "area": area,
        "run_utc": run.isoformat(),
        "start_utc": start.isoformat(),
        "end_utc": end.isoformat(),
        "file": path.name,
        "source": "numerical snowfall field before PNG rendering",
        "statistics": result,
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / (path.stem + ".json")).write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Alpen tabel: {model}, {len(result)} regio's uit {path.name}", flush=True)
    if not result:
        print(f'::warning::Alpen tabel: 0 hoogtezones in {path.name}; controleer DEM/gebied', flush=True)
    return True


def capture_numeric_field(data, x, y, area, run, start, end, model):
    """Capture a snowfall map directly BEFORE Matplotlib masks / plots it.

    This is the reliable source of numbers. It does not modify the source data
    or the original plotting function in any way.
    """
    area = str(area).lower()
    if (area not in ('alps', 'full') or model not in MODEL_LABELS or
            (area == 'full' and model not in MID_MODELS)):
        return False
    try:
        if not isinstance(run, datetime):
            return False
        if run.tzinfo is None:
            run = run.replace(tzinfo=timezone.utc)
        run = run.astimezone(timezone.utc)
        start = int(start)
        end = int(end)
        if end <= start:
            return False
        data = np.ma.asarray(data)
        if data.ndim != 2:
            return False
        # Give capture_figure a single exact numeric layer.  This retains
        # the existing polygon / altitude / percentile logic and file format.
        fake_fig = types.SimpleNamespace(_snow_region_layers=[{
            'z': data, 'x': np.asarray(x), 'y': np.asarray(y),
            'levels': None, 'zorder': 100,
        }])
        filename = (
            f'{model}_sneeuwval_{area}_{run:%Y%m%d_%H}z_'
            f'f{start:03d}-{end:03d}.png'
        )
        return capture_figure(fake_fig, filename)
    except Exception as exc:
        print(f'::warning::Alpen tabel direct capture: {exc}', flush=True)
        return False


def install_module_capture(namespace):
    """Instrument model-local load_dem() and plot_snowfall() functions.

    Called after model functions are defined and before main() starts.
    Works even if a model uses a custom plotting backend / Figure.savefig.
    A figure-level fallback is installed for nonstandard models.
    """
    module = str(namespace.get('__file__', 'unknown')).split('/')[-1]
    raw_label = str(namespace.get('FILE_PREFIX') or namespace.get('MODEL_LABEL') or module).lower()
    if 'hybrid' in raw_label:
        model = 'hybrid'
    elif 'icon_eu' in raw_label or 'icon-eu' in raw_label:
        model = 'icon_eu'
    elif 'gfs' in raw_label:
        model = 'gfs'
    elif 'ecmwf' in raw_label:
        model = 'ecmwf'
    elif 'ch2' in raw_label:
        model = None  # ICON-CH2 is disabled
    elif 'd2' in raw_label:
        model = 'icon_d2'
    else:
        model = None

    dem_func = namespace.get('load_dem')
    if callable(dem_func) and not getattr(dem_func, '_snow_v2_dem', False):
        @functools.wraps(dem_func)
        def dem_wrapper(*args, **kwargs):
            result = dem_func(*args, **kwargs)
            if isinstance(result, (tuple, list)) and len(result) >= 3:
                register_dem(result[0], result[1], result[2])
            return result
        dem_wrapper._snow_v2_dem = True
        namespace['load_dem'] = dem_wrapper
        print(f'Alpen tabel: {module} DEM-hook actief', flush=True)

    # ICON-D2 draws its snowline using the model surface height (HSURF).
    # That field is the terrain on the same native x/y grid as snowfall.
    # Capture it before calculating regional height bands; unlike ECMWF,
    # SnowAll_ICON-D2.py has no load_dem() function.
    alt_func = namespace.get('plot_altitude')
    if model == 'icon_d2' and callable(alt_func) and not getattr(alt_func, '_snow_v3_alt', False):
        alt_signature = inspect.signature(alt_func)
        @functools.wraps(alt_func)
        def altitude_wrapper(*args, **kwargs):
            try:
                bound = alt_signature.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                a = dict(bound.arguments)
                # Dark/slate adapter may replace plot_altitude with *args/**kwargs.
                # Positional layout is defined by SnowAll_ICON-D2.py.
                if 'x' not in a or 'y' not in a or 'kind' not in a:
                    fields = ('field','x','y','extent','area','run','step','kind','hsurf')
                    a = dict(zip(fields,args))
                    a.update(kwargs)
                if a.get('kind') == 'snowlmt' and a.get('hsurf') is not None:
                    register_dem(a['x'], a['y'], a['hsurf'])
            except Exception as exc:
                print(f'::warning::ICON-D2 HSURF registratie: {exc}', flush=True)
            return alt_func(*args, **kwargs)
        altitude_wrapper._snow_v3_alt = True
        namespace['plot_altitude'] = altitude_wrapper
        print('Alpen tabel: ICON-D2 HSURF hoogte-hook actief', flush=True)

    plot_func = namespace.get('plot_snowfall')
    if callable(plot_func) and model and not getattr(plot_func, '_snow_v3_plot', False):
        signature = inspect.signature(plot_func)
        @functools.wraps(plot_func)
        def plot_wrapper(*args, **kwargs):
            try:
                bound = signature.bind_partial(*args, **kwargs)
                bound.apply_defaults()
                p = dict(bound.arguments)
                # A style adapter may expose only (*args, **kwargs). Extract
                # original positional parameters from the verified source APIs.
                needed = {'data','x','y','area','run','start','end'}
                if not needed.issubset(p):
                    if model == 'icon_d2':
                        fields = ('data','x','y','extent','area','run','name','start','end')
                    else:
                        fields = ('data','x','y','extent','area','run','start','end','rain','total')
                    p = dict(zip(fields,args))
                    p.update(kwargs)
                if needed.issubset(p):
                    # Exclude ground-snow and cumulative plots.
                    is_ground = model != 'icon_d2' and p.get('rain', None) is None
                    cumulative_d2 = (model == 'icon_d2' and
                                     not str(p.get('name','')).lower().startswith('dag'))
                    if not is_ground and not p.get('total', False) and not cumulative_d2:
                        capture_numeric_field(p['data'],p['x'],p['y'],
                            p['area'],p['run'],p['start'],p['end'],model)
                else:
                    print(f'::warning::Alpen tabel {model}: onbekende plot-signature', flush=True)
            except Exception as exc:
                print(f'::warning::Alpen tabel plot wrapper: {exc}', flush=True)
            return plot_func(*args, **kwargs)
        plot_wrapper._snow_v3_plot = True
        namespace['plot_snowfall'] = plot_wrapper
        print(f'Alpen tabel: {module} directe sneeuwval-hook actief ({model})', flush=True)

    # Catch plots made by models without a matching plot_snowfall function.
    install_matplotlib_capture()


def install_matplotlib_capture():
    """Non-invasive, process-local capture of already computed numerical maps.

    This hook never changes what the science model plots. If extraction fails,
    it logs the problem and leaves normal map generation untouched.
    """
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    if getattr(Figure.savefig, "_snow_tables_capture", False):
        return

    original_contourf = Axes.contourf
    original_pcolormesh = Axes.pcolormesh
    original_savefig = Figure.savefig

    def remember(self, kind, args, kwargs):
        try:
            if len(args) < 3:
                return
            x, y, z = args[:3]
            z = np.ma.asarray(z)
            if z.ndim != 2 or min(z.shape) < 80:
                return
            entry = {
                "kind": kind,
                "x": np.asarray(x),
                "y": np.asarray(y),
                "z": z,
                "levels": kwargs.get("levels", args[3] if kind == "contourf" and len(args) > 3 else None),
                "zorder": kwargs.get("zorder", 0),
            }
            layers = getattr(self.figure, "_snow_region_layers", None)
            if layers is None:
                layers = []
                setattr(self.figure, "_snow_region_layers", layers)
            layers.append(entry)
        except Exception:
            pass

    def contourf(self, *args, **kwargs):
        remember(self, "contourf", args, kwargs)
        return original_contourf(self, *args, **kwargs)

    def pcolormesh(self, *args, **kwargs):
        remember(self, "pcolormesh", args, kwargs)
        return original_pcolormesh(self, *args, **kwargs)

    def savefig(self, fname, *args, **kwargs):
        try:
            capture_figure(self, fname)
        except Exception as exc:
            print(f"::warning::Alpen tabel capture overgeslagen: {exc}", flush=True)
        return original_savefig(self, fname, *args, **kwargs)

    setattr(savefig, "_snow_tables_capture", True)
    Axes.contourf = contourf
    Axes.pcolormesh = pcolormesh
    Figure.savefig = savefig


def _local_hours_overlap(start, end, day):
    local_start = datetime.combine(day, clocktime.min, tzinfo=LOCAL_TZ)
    local_end = datetime.combine(day + timedelta(days=1), clocktime.min, tzinfo=LOCAL_TZ)
    return max(0.0, (min(end, local_end.astimezone(timezone.utc)) -
                     max(start, local_start.astimezone(timezone.utc))).total_seconds() / 3600)


def model_daily_stats(records, date, region_id, altitude):
    """Aggregate only UNIQUE forecast hours within one Belgian calendar day.

    Several plotting hooks can record the same interval twice, or a cumulative
    0-48h map in addition to the individual daily maps. The old implementation
    counted all intervals and rejected days with >26 hours, which could hide
    Saturday between Friday and Sunday. For each distinct time segment we now
    choose the SHORTEST source interval covering it, so a 0-48h cumulative
    map cannot double-count daily maps. As before, an interval crossing a local
    midnight is distributed uniformly by its overlapping hours; no new
    meteorological calculation is introduced.
    """
    day_start = datetime.combine(date, clocktime.min, tzinfo=LOCAL_TZ).astimezone(timezone.utc)
    day_end = datetime.combine(date + timedelta(days=1), clocktime.min,
                               tzinfo=LOCAL_TZ).astimezone(timezone.utc)

    sources = []
    boundaries = {day_start, day_end}
    for row in records:
        stats = row.get('statistics', {}).get(region_id, {}).get(str(altitude))
        if not stats:
            continue
        try:
            start = datetime.fromisoformat(row['start_utc']).astimezone(timezone.utc)
            end = datetime.fromisoformat(row['end_utc']).astimezone(timezone.utc)
            duration = (end - start).total_seconds()
            if duration <= 0:
                continue
            left = max(start, day_start)
            right = min(end, day_end)
            if right <= left:
                continue
            low, high = float(stats['q25']), float(stats['q75'])
            if not all(map(math.isfinite, (low, high))):
                continue
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
        sources.append((start, end, duration, low, high, str(row.get('file', ''))))
        boundaries.update((left, right))

    if not sources:
        return None

    lo = hi = coverage_seconds = 0.0
    used = set()
    ordered = sorted(boundaries)
    for left, right in zip(ordered, ordered[1:]):
        segment_seconds = (right - left).total_seconds()
        if segment_seconds <= 0:
            continue
        candidates = [r for r in sources if r[0] <= left and r[1] >= right]
        if not candidates:
            continue
        # Prefer individual/day maps over a 0-48h cumulative map; if two
        # capture hooks saved the same interval, only one contributes.
        source = min(candidates, key=lambda r: (r[2], r[0], r[5]))
        portion = segment_seconds / source[2]
        lo += source[3] * portion
        hi += source[4] * portion
        coverage_seconds += segment_seconds
        used.add(source[5])

    coverage = coverage_seconds / 3600.0
    expected_day_hours = (day_end - day_start).total_seconds() / 3600.0
    if coverage < 3.0 or coverage > expected_day_hours + 0.01:
        return None
    return {'q25': lo, 'q75': hi,
            'coverage_hours': round(coverage, 1), 'files': sorted(used)}


def _round_to_nearest_five(cm):
    """Round snowfall to the nearest 5 cm, using half-up for exact ties.

    Both percentiles are rounded separately; never systematically widen
    a displayed range just to reach multiples of 5.
    """
    return int(5 * math.floor(max(0.0, float(cm)) / 5.0 + 0.5))


def _range_text(lo, hi, step=5):
    """Display P25-P75 rounded to the nearest 5 cm independently.

    Example: P25 = 3.8 cm and P75 = 17 cm becomes 5–15 cm.
    If the rounded endpoints coincide, show a single value rather than
    creating a fictitious 5 cm spread.
    """
    if lo is None or hi is None:
        return "–"
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        return "–"
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        return "–"
    a, b = (int(step * math.floor(max(0.0, v) / step + 0.5)) for v in (lo, hi))
    return str(a) if a == b else f"{a}–{b}"


@lru_cache(maxsize=2048)
def _pixel_vectors(path: str, key: str):
    """Load only one region/altitude pair from an ephemeral capture sidecar."""
    try:
        with np.load(path, allow_pickle=False) as source:
            idx = np.asarray(source[f'{key}_idx'], dtype=np.int32).copy()
            cm = np.asarray(source[f'{key}_cm'], dtype=np.float32).copy()
        if idx.ndim != 1 or cm.ndim != 1 or len(idx) != len(cm):
            return None
        if len(idx) < MIN_PIXELS or np.any(idx < 0) or not np.isfinite(cm).all():
            return None
        return idx, cm
    except (KeyError, OSError, ValueError, EOFError):
        return None


def _actual_cumulative_range(records, dates, indices, region_id, altitude, partial, step=5):
    """P25/P75 of each pixel's accumulated snowfall in the displayed period.

    We take the shortest unique source covering each time interval, in case
    a cumulative plot slipped into the snapshots alongside daily maps. Each
    interval contributes once; its units are snowfall in cm across the WHOLE
    interval. Crossing midnight does not change the period total. Pixels
    lacking even one interval are excluded rather than silently set to zero.
    """
    if not indices:
        return None
    first = datetime.combine(dates[indices[0]], clocktime.min, tzinfo=LOCAL_TZ).astimezone(timezone.utc)
    last = datetime.combine(dates[indices[-1]] + timedelta(days=1),
                            clocktime.min, tzinfo=LOCAL_TZ).astimezone(timezone.utc)
    key = f'{region_id}_{altitude}'
    sources = []
    for row in records:
        if key not in {
            f'{region_id}_{a}' for a in row.get('statistics', {}).get(region_id, {})
        }:
            continue
        file_name = row.get('pixel_file')
        grid_id = row.get('grid_id')
        if not file_name or not grid_id:
            continue
        try:
            a = datetime.fromisoformat(row['start_utc']).astimezone(timezone.utc)
            b = datetime.fromisoformat(row['end_utc']).astimezone(timezone.utc)
        except (KeyError, ValueError, TypeError):
            continue
        if b <= a or b <= first or a >= last:
            continue
        pixels = _pixel_vectors(str(CACHE / Path(file_name).name), key)
        if pixels is None:
            continue
        sources.append((a, b, (b-a).total_seconds(), grid_id, pixels,
                        str(row.get('file', ''))))
    if not sources or len({r[3] for r in sources}) != 1:
        return None

    first_data = max(first, min(x[0] for x in sources))
    last_data = min(last, max(x[1] for x in sources))
    if last_data <= first_data:
        return None
    boundaries = {first_data, last_data}
    for a, b, *_ in sources:
        boundaries.add(max(first_data, min(last_data, a)))
        boundaries.add(max(first_data, min(last_data, b)))

    selected = []
    temporal_coverage = 0.0
    for start, end in zip(sorted(boundaries), sorted(boundaries)[1:]):
        seconds = (end - start).total_seconds()
        if seconds <= 0:
            continue
        candidates = [r for r in sources if r[0] <= start and r[1] >= end]
        if not candidates:
            return None  # A true gap inside the required forecast period.
        source = min(candidates, key=lambda r: (r[2], r[0], r[5]))
        selected.append((source[4], seconds, seconds / source[2]))
        temporal_coverage += seconds
    if not selected or temporal_coverage < (last_data-first_data).total_seconds() - 1.0:
        return None

    grid_length = 1 + max(int(pair[0][0].max()) for pair in selected)
    total_cm = np.zeros(grid_length, dtype=np.float32)
    pixel_coverage = np.zeros(grid_length, dtype=np.float32)
    for (idx, amount), seconds, factor in selected:
        np.add.at(total_cm, idx, amount * factor)
        np.add.at(pixel_coverage, idx, seconds)
    good = pixel_coverage >= temporal_coverage - 1.0
    if np.count_nonzero(good) < MIN_PIXELS:
        return None
    low, high = np.percentile(total_cm[good], (25, 75))
    return {
        'available': True,
        'range_cm': _range_text(float(low), float(high), step),
        'low_cm': round(float(low), 1),
        'high_cm': round(float(high), 1),
        'coverage_hours': round(temporal_coverage/3600, 1),
        'partial': bool(partial),
        'day_count': len(indices),
        'method': 'p25_p75_of_pixelwise_cumulative_snow',
        'pixels': int(np.count_nonzero(good)),
    }


def _sum_visible_day_ranges(cells, indices, step=5):
    """Indicative snowfall range across precisely the displayed calendar days.

    Source snapshots currently contain regional daily quantiles, not the full
    per-pixel cumulative field in older snapshots. Summing lower/upper daily quantiles therefore
    gives an *indicative* period range, not the spatial q25/q75 of accumulated
    snow. Missing days must not silently be treated as zero snowfall.
    """
    unavailable = {"available": False, "range_cm": "–"}
    if not indices:
        return unavailable

    daily = []
    for i in indices:
        if not isinstance(i, int) or i < 0 or i >= len(cells):
            return unavailable
        cell = cells[i]
        if not cell.get("available"):
            return unavailable
        try:
            lo = float(cell["low_cm"])
            hi = float(cell["high_cm"])
        except (KeyError, TypeError, ValueError):
            return unavailable
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi):
            return unavailable
        daily.append(cell)

    low = sum(float(c["low_cm"]) for c in daily)
    high = sum(float(c["high_cm"]) for c in daily)
    partial = any(bool(c.get("partial")) for c in daily)
    return {
        "available": True,
        "range_cm": _range_text(low, high, step),
        "low_cm": round(low, 1),
        "high_cm": round(high, 1),
        "coverage_hours": round(sum(float(c.get("coverage_hours", 0)) for c in daily), 1),
        "partial": partial,
        "day_count": len(daily),
        "method": "indicative_sum_of_daily_regional_q25_q75",
    }


def build_summary(now_utc: datetime | None = None, *, area="alps"):
    """Build distinct per-model tables for their available forecast dates.

    Hybrid and ICON-D2 show up to three touched calendar dates (48h); ECMWF seven.
    The date window starts today, and empty future days are never fabricated.
    ICON-CH2 is never included.
    """
    if area not in ('alps', 'full'):
        raise ValueError(f'Unknown table domain: {area}')
    regions = MID_REGIONS if area == 'full' else REGIONS
    altitudes = MID_ALTITUDES if area == 'full' else ALTITUDES
    model_labels = MID_MODELS if area == 'full' else MODEL_LABELS
    step = 1 if area == 'full' else 5
    now_utc = now_utc or datetime.now(timezone.utc)
    today = now_utc.astimezone(LOCAL_TZ).date()
    # Seven local calendar dates, INCLUDING today. Previous versions silently
    # discarded today's forecasts and capped ECMWF at five days.
    dates = [today + timedelta(days=i) for i in range(7)]
    by_model = {name: [] for name in model_labels}
    for file in sorted(CACHE.glob("*.json")) if CACHE.exists() else ():
        try:
            row = json.loads(file.read_text(encoding="utf-8"))
            model = row.get("model")
            # Legacy snapshots (without an area) were Alps-only. The
            # two domains must never share time coverage or statistics.
            row_area = row.get('area', 'full' if '_full_' in file.name else 'alps')
            if model in by_model and row_area == area:
                by_model[model].append(row)
        except (OSError, ValueError):
            continue
    # Do not combine two forecast initialization times for one model.
    for model, rows in by_model.items():
        if rows:
            latest = max(x["run_utc"] for x in rows)
            by_model[model] = [x for x in rows if x["run_utc"] == latest]
    summary = {
        "generated_at_utc": now_utc.isoformat(),
        "dates": [x.isoformat() for x in dates],
        "area": area,
        "rounding_cm": step,
        "altitudes_m": list(altitudes),
        "regions": [{"id": rid, "name": label} for rid, label, _ in regions],
        "model_labels": model_labels,
        "model_runs": {m: (v[0]["run_utc"] if v else None) for m, v in by_model.items()},
        "models_found": {m: len(v) for m, v in by_model.items()},
        "method": (
            "Afzonderlijke modellen; geen menging. "
            "Ruimtelijke 25e–75e percentielen binnen +/-100 m van de aangegeven hoogte. "
            "Overlappende dag- en cumulatieve kaartintervallen worden niet dubbel geteld. "
            "Dagtotalen zijn benaderingen indien modelkaart-intervallen niet met kalenderdagen "
            "samenvallen. Gedeeltelijke dagen zijn als zodanig aangeduid; geen volledige 24u-som. "
            "De totaalkolom is P25–P75 van per-pixel gecumuleerde sneeuwval over "
            "de getoonde modelperiode (indien rasterbijlagen beschikbaar zijn), "
            "anders een duidelijk gemarkeerde indicatieve som van dagpercentielen. "
            "Ontbrekende dagcellen geven geen volledig cumulatief totaal. "
            f"Beide grenswaarden zijn afzonderlijk op {step} cm afgerond. "
            "Regiogrenzen zijn benaderde berggebiedpolygonen."
        ),
        "data": {},
        "available_day_indices": {},
        "totals": {},  # model -> region -> altitude -> total over displayed dates
    }
    for model in model_labels:
        model_data = {}
        day_available = set()
        for region_id, _label, _poly in regions:
            model_data[region_id] = {}
            for alt in altitudes:
                cells = []
                for i, day in enumerate(dates):
                    val = model_daily_stats(by_model[model], day, region_id, alt)
                    if val is None:
                        cells.append({"range_cm": "–", "available": False})
                        continue
                    day_available.add(i)
                    cells.append({
                        "range_cm": _range_text(val["q25"], val["q75"], step),
                        "low_cm": round(float(val["q25"]), 1),
                        "high_cm": round(float(val["q75"]), 1),
                        "coverage_hours": val["coverage_hours"],
                        "partial": val["coverage_hours"] < 23.5,
                        "available": True,
                    })
                model_data[region_id][str(alt)] = cells
        summary["data"][model] = model_data
        # Never skip an interior calendar day to fill the forecast columns. A
        # 48-hour run started Friday can touch Friday, Saturday and Sunday;
        # Friday-to-Sunday 48h run must show all THREE dates, including partial Sunday.
        # Display consecutive dates from the first through the last observed
        # date, capped at 3 touched dates (48h models) or seven (ECMWF).
        # Missing interior dates get an explicit dash rather than disappearing.
        observed = sorted(day_available)
        if observed:
            first = observed[0]
            last = min(observed[-1], first + MODEL_MAX_DISPLAY_DAYS[model] - 1)
            indices = list(range(first, last + 1))
        else:
            indices = []
        summary["available_day_indices"][model] = indices
        totals_for_model = {}
        for region_id, _label, _poly in regions:
            totals_for_model[region_id] = {}
            for alt in altitudes:
                daily = model_data[region_id][str(alt)]
                fallback = _sum_visible_day_ranges(daily, indices, step)
                if fallback['available']:
                    exact = _actual_cumulative_range(
                        by_model[model], dates, indices, region_id, alt,
                        bool(fallback.get('partial')), step)
                    totals_for_model[region_id][str(alt)] = exact or fallback
                else:
                    totals_for_model[region_id][str(alt)] = fallback
        summary['totals'][model] = totals_for_model
    return summary


HTML_STYLES = r"""
<style>
#alpine-snow-tables { color:#e9eef5; margin:24px auto; max-width:1380px; padding:0 16px; font-family:system-ui,-apple-system,'Segoe UI',sans-serif; }
#alpine-snow-tables .as-panel {background:#172232;border:1px solid #35445c;border-radius:16px;padding:20px;box-shadow:0 12px 32px rgba(0,0,0,.16)}
#alpine-snow-tables h2 {font-size:clamp(1.25rem,3vw,1.8rem);margin:0 0 8px;color:#fff;letter-spacing:-.02em}
#alpine-snow-tables p {line-height:1.5;margin:5px 0 14px;color:#bdc9db;font-size:.91rem}
#alpine-snow-tables .as-tabs {display:flex;flex-wrap:wrap;gap:9px;margin:12px 0 6px}
#alpine-snow-tables .as-tab {background:#243248;color:#e5eef9;border:1px solid #566782;padding:9px 18px;border-radius:10px;font-size:.95rem;cursor:pointer}
#alpine-snow-tables .as-tab:hover {background:#30445f}
#alpine-snow-tables .as-tab[aria-selected="true"] {background:#e3edf8;color:#182639;font-weight:750}
#alpine-snow-tables .as-alt {font-size:1.08rem;margin:22px 0 10px;font-weight:700;color:#f3f7ff}
#alpine-snow-tables .as-scroll {width:100%;overflow:auto;scrollbar-color:#526584 #152030;border-radius:10px;border:1px solid #35445c}
#alpine-snow-tables table {border-collapse:separate;border-spacing:0;min-width:600px;width:100%;font-size:.87rem;font-variant-numeric:tabular-nums}
#alpine-snow-tables th,#alpine-snow-tables td {padding:9px 11px;border-bottom:1px solid #2c3a50;white-space:nowrap;text-align:center}
#alpine-snow-tables th {background:#243248;position:sticky;top:0;color:#e6eefc;font-weight:700}
#alpine-snow-tables th:first-child,#alpine-snow-tables td:first-child{text-align:left;position:sticky;left:0;z-index:1;background:#1a293c;min-width:185px}
#alpine-snow-tables th:first-child {background:#243248;z-index:2}
#alpine-snow-tables tr:last-child td {border-bottom:0}
#alpine-snow-tables th.as-total,#alpine-snow-tables td.as-total {background:#253e58;border-left:2px solid #7188a8;font-weight:750}
#alpine-snow-tables tbody tr:hover td.as-total {background:#385674}
#alpine-snow-tables tbody tr:hover td {background:#263b54}
#alpine-snow-tables td.as-none {color:#8391a6}
#alpine-snow-tables td.as-light {color:#c6ddf3}
#alpine-snow-tables td.as-medium {color:#b9e7e0;font-weight:650}
#alpine-snow-tables td.as-heavy {color:#ffdf91;font-weight:750}
#alpine-snow-tables .as-foot {font-size:.78rem;color:#a7b6c9;margin-top:14px}
#alpine-snow-tables .as-badge {display:inline-block;border:1px solid #49617d;border-radius:7px;color:#c9daea;padding:3px 7px;font-size:.72rem;margin-left:5px;vertical-align:middle}
/* Native model selection: no JavaScript, no fetch, no stale JS cache. */
#alpine-snow-tables .as-switcher {display:flex;flex-wrap:wrap;gap:9px;margin-top:14px;align-items:center}
#alpine-snow-tables .as-model-radio {position:absolute;width:1px;height:1px;opacity:0;overflow:hidden;clip-path:inset(50%)}
#alpine-snow-tables .as-switcher label.as-tab {display:inline-flex;align-items:center;justify-content:center;min-height:42px;user-select:none;cursor:pointer}
#alpine-snow-tables .as-model-radio:checked + label.as-tab {background:#e3edf8;color:#182639;border-color:#dbe8f8;font-weight:750}
#alpine-snow-tables .as-model-radio:focus-visible + label.as-tab {outline:3px solid #8accff;outline-offset:2px}
#alpine-snow-tables .as-model-view {display:none;flex:0 0 100%;width:100%;min-width:0;margin:8px 0 0}
#alpine-snow-tables #as-choice-hybrid:checked ~ .as-model-hybrid,
#alpine-snow-tables #as-choice-icon_d2:checked ~ .as-model-icon_d2,
#alpine-snow-tables #as-choice-ecmwf:checked ~ .as-model-ecmwf,
#alpine-snow-tables #as-choice-gfs:checked ~ .as-model-gfs,
#alpine-snow-tables #as-choice-icon_eu:checked ~ .as-model-icon_eu {display:block}
#alpine-snow-tables .as-empty {padding:14px 16px;background:#25344b;border:1px solid #485b76;border-radius:10px}
/* Five independent, native height choices inside each model pane. */
#alpine-snow-tables .as-height-picker {display:flex;flex-wrap:wrap;align-items:center;gap:7px;margin:16px 0 8px}
#alpine-snow-tables .as-height-radio {position:absolute;width:1px;height:1px;opacity:0;overflow:hidden;clip-path:inset(50%)}
#alpine-snow-tables .as-height-picker label.as-height-button {display:inline-flex;align-items:center;justify-content:center;min-height:38px;padding:7px 15px;background:#243248;color:#e5eef9;border:1px solid #566782;border-radius:9px;cursor:pointer;user-select:none;font-size:.87rem}
#alpine-snow-tables .as-height-picker label.as-height-button:hover {background:#30445f}
#alpine-snow-tables .as-height-radio:checked + label.as-height-button {background:#e3edf8;color:#182639;border-color:#dbe8f8;font-weight:750}
#alpine-snow-tables .as-height-radio:focus-visible + label.as-height-button {outline:3px solid #8accff;outline-offset:2px}
#alpine-snow-tables .as-height-view {display:none;flex:0 0 100%;width:100%;min-width:0}
#alpine-snow-tables .as-alt-helper {font-size:.79rem;color:#a7b6c9;flex:0 0 100%;margin:3px 0 6px}

/* Hide any legacy ICON-CH2 panels with predictable IDs or data-model attributes. */
#tab-icon_ch2,#tab-icon-ch2,#panel-icon_ch2,#panel-icon-ch2,[data-model="icon_ch2"],[data-model="icon-ch2"]{display:none!important}
</style>
"""
HEIGHT_SELECTORS = "\n".join(
    f'#alpine-snow-tables #as-height-{model}-{alt}:checked ~ .as-height-view-{model}-{alt}{{display:block}}'
    for model in MODEL_LABELS for alt in ALTITUDES
)
HTML_STYLES = HTML_STYLES.replace('</style>', HEIGHT_SELECTORS + '\n</style>')


def render_table_section(summary):
    """Render each model table into HTML at build time.

    Native radio buttons switch models without JavaScript.  In particular,
    they keep working when GitHub Pages/browser caches stale JS, when fetch()
    is unavailable, or when only one model supplied usable data.  Three
    choices are *always* visible; missing models explicitly say so.
    """
    medium = summary.get('area') == 'full'
    names = MID_MODELS if medium else MODEL_LABELS
    order = ('ecmwf', 'gfs', 'icon_eu') if medium else ('hybrid', 'icon_d2', 'ecmwf', 'gfs', 'icon_eu')
    date_list = summary.get("dates") or []
    regions = summary.get("regions") or []
    altitudes = summary.get("altitudes_m") or list(ALTITUDES)
    available = summary.get("available_day_indices") or {}
    table_data = summary.get("data") or {}
    totals = summary.get("totals") or {}

    def short_date(ymd):
        day = datetime.strptime(ymd, "%Y-%m-%d")
        weekdays = ("ma", "di", "wo", "do", "vr", "za", "zo")
        return f"{weekdays[day.weekday()]} {day:%d/%m}"

    if summary.get("generated_at_utc"):
        try:
            updated = datetime.fromisoformat(summary["generated_at_utc"])
            updated_str = updated.astimezone(LOCAL_TZ).strftime("%d/%m %H:%M")
        except (ValueError, TypeError):
            updated_str = "onbekend"
    else:
        updated_str = "onbekend"

    # Keep the native input and its visible label as siblings of the output
    # elements, making the CSS sibling selectors reliable in every browser.
    selected_model = next((m for m in order if available.get(m)), order[0])
    choices = []
    for model in order:
        count = len(available.get(model, []))
        label = f"{names[model]}" + (f" ({count} d)" if count else " (geen data)")
        choices.append(
            f'<input class="as-model-radio" type="radio" name="as-active-model" '
            f'id="as-choice-{model}" value="{model}"'
            + (' checked' if model == selected_model else '') + '>\n'
            + f'<label class="as-tab" for="as-choice-{model}">{escape(label)}</label>'
        )

    views = []
    for model in order:
        indices = [i for i in available.get(model, [])
                   if isinstance(i, int) and 0 <= i < len(date_list)]
        indices = indices[:MODEL_MAX_DISPLAY_DAYS[model]]
        if not indices:
            body = (
                f'<p class="as-empty">Voor {escape(names[model])} zijn in deze run '
                'geen regionale sneeuwvelden beschikbaar. De andere modellen '
                'kunnen wel gegevens bevatten.</p>'
            )
        else:
            horizon = ('maximaal 7 kalenderdagen' if model in ('ecmwf','gfs') else 'maximaal 5 kalenderdagen (+120 uur)' if model=='icon_eu' else '48 uur (maximaal 3 kalenderdagen)')
            body = (
                f'<p><strong>{escape(names[model])}</strong> · '
                f'{len(indices)} kalenderdag(en) · {horizon} · '
                f'bijgewerkt {escape(updated_str)}. '
                'Een * duidt een gedeeltelijke dag aan.</p>'
            )

            # Produce all five tables at build time. A second layer of native
            # radio buttons shows only ONE selected altitude at a time.
            height_choices, height_views = [], []
            default_height = (600 if medium else 1500)
            if default_height not in altitudes: default_height = altitudes[0]
            for altitude in altitudes:
                height_choices.append(
                    f'<input class="as-height-radio" type="radio" '
                    f'name="as-height-choice-{model}" '
                    f'id="as-height-{model}-{altitude}" value="{altitude}"'
                    + (' checked' if altitude == default_height else '') + '>'
                    + f'<label class="as-height-button" for="as-height-{model}-{altitude}">{altitude} m</label>'
                )
                col_heads = ''.join(
                    f'<th scope="col">{escape(short_date(date_list[i]))}</th>'
                    for i in indices
                )
                col_heads += (
                    '<th scope="col" class="as-total" '
                    'title="Cumulatieve sneeuwval over de getoonde periode, in cm">'
                    'Totaal</th>'
                )
                rows = []
                for region in regions:
                    values = (table_data.get(model, {}).get(region['id'], {})
                              .get(str(altitude), []))
                    cols = []
                    for i in indices:
                        cell = values[i] if i < len(values) else {}
                        present = bool(cell.get('available'))
                        amount = cell.get('range_cm', '–') if present else '–'
                        high = cell.get('high_cm')
                        css_class = ('as-none' if not present else
                                     'as-heavy' if isinstance(high, (int,float)) and high >= 30 else
                                     'as-medium' if isinstance(high, (int,float)) and high >= 10 else
                                     'as-light')
                        partial = bool(present and cell.get('partial'))
                        tooltip = (
                            ('Gedeeltelijke dag' if partial else 'Dagberekening')
                            + (f" · {cell['coverage_hours']} uur" if cell.get('coverage_hours') is not None else '')
                        ) if present else 'Geen data voor deze regio/hoogte'
                        cols.append(
                            f'<td class="{css_class}" title="{escape(tooltip, quote=True)}">'
                            f'{escape(str(amount))}{"*" if partial else ""}</td>'
                        )
                    period = (totals.get(model, {}).get(region['id'], {})
                              .get(str(altitude), {}))
                    total_ok = bool(period.get('available'))
                    total_high = period.get('high_cm')
                    total_class = ('as-none' if not total_ok else
                                   'as-heavy' if isinstance(total_high, (int, float)) and total_high >= 30 else
                                   'as-medium' if isinstance(total_high, (int, float)) and total_high >= 10 else
                                   'as-light')
                    total_partial = total_ok and bool(period.get('partial'))
                    total_exact = period.get('method') == 'p25_p75_of_pixelwise_cumulative_snow'
                    total_title = (
                        ('P25-P75 van per-pixel gecumuleerde sneeuwval' if total_exact else
                         'Indicatieve som van dagelijkse P25-P75 ranges')
                        + (f" · {period['coverage_hours']} uur" if period.get('coverage_hours') is not None else '')
                        + (' · bevat gedeeltelijke dag' if total_partial else '')
                    ) if total_ok else 'Geen volledig totaal: minstens een dag heeft onvoldoende gegevens'
                    cols.append(
                        f'<td class="as-total {total_class}" title="{escape(total_title, quote=True)}">'
                        f'{escape(str(period.get("range_cm", "–")))}'
                        f'{"*" if total_partial else ""}'
                        f'{"†" if total_ok and not total_exact else ""}</td>'
                    )
                    rows.append(
                        f'<tr><td>{escape(str(region["name"]))}</td>{"".join(cols)}</tr>'
                    )
                table_html = (
                    '<div class="as-scroll"><table><thead><tr>'
                    f'<th scope="col">Regio</th>{col_heads}</tr></thead>'
                    f'<tbody>{"".join(rows)}</tbody></table></div>'
                )
                height_views.append(
                    f'<div class="as-height-view as-height-view-{model}-{altitude}" '
                    f'data-altitude="{altitude}">'
                    f'<h3 class="as-alt">{altitude} m hoogte · cm sneeuwval</h3>'
                    f'{table_html}</div>'
                )
            body += (
                '<div class="as-height-picker" role="group" aria-label="Kies de hoogte">'
                + ''.join(height_choices)
                + '<div class="as-alt-helper">Sneeuwval in de hoogteband van '
                  '±100 m rond de gekozen hoogte.</div>'
                + ''.join(height_views)
                + '</div>'
            )
        views.append(
            f'<div class="as-model-view as-model-{model}" data-content-model="{model}">'
            f'{body}</div>'
        )

    if medium:
        heading = ('<h2>Sneeuwverwachting middelgebergtes '
                   '<span class="as-badge">ECMWF/GFS tot 7 dagen · ICON-EU tot 5 dagen</span></h2>'
                   '<p>Kies het weermodel en de hoogte. Verwachte verse sneeuw per dag en '
                   'cumulatief, op basis van de bestaande gedownscalede Benelux-kaartvelden. '
                   'Hybrid en ICON-D2 hebben hier geen gepubliceerde volledige gebiedsvoorspelling.</p>')
        foot = ('<p class="as-foot">Ranges: ruimtelijke P25–P75 op de gekozen hoogte (±100 m), '
                'afgerond op 1 cm. Totaal: P25–P75 van per rastercel opgetelde sneeuwval; '
                '†: indicatieve som van dagranges. *: gedeeltelijke dag. '
                '–: onvoldoende geldige rastercellen (minimaal 15 vereist) of ontbrekende data, '
                'niet 0 cm. Regiogrenzen zijn indicatief; hoge banden kunnen ontbreken '
                'door de beperkte hoogte van het gebied of de resolutie van het hoogtemodel. '
                'Dagwaarden over middernacht worden naar tijdsduur verdeeld.</p>')
        html = ('<section id="mid-snow-tables" aria-label="Sneeuwverwachting middelgebergtes">'
                '<div class="as-panel">' + heading +
                '<div class="as-switcher" role="group" aria-label="Kies een weermodel">' +
                ''.join(choices) + ''.join(views) + '</div>' + foot + '</div></section>')
        # Independent radio names and IDs: the Alpine controls are unaffected.
        return html.replace('id="as-', 'id="mid-as-').replace('for="as-', 'for="mid-as-').replace('name="as-', 'name="mid-as-')
    return (
        '<section id="alpine-snow-tables" aria-label="Sneeuwverwachting per Alpenregio">' 
        '<div class="as-panel">'
        '<h2>❄️ Sneeuwverwachting per Alpenregio '
        '<span class="as-badge">ECMWF tot 7 dagen</span></h2>'
        '<p>Kies eerst het weermodel en daarna de hoogte. '
        'Hybrid en ICON-D2 tonen de kalenderdagen die hun 48-uursperiode raken '
        '(soms 3 dagen); ECMWF/GFS tot 7 dagen en ICON-EU tot 5 dagen. '
        'Ranges gebruiken echte numerieke modelvelden met afronding naar het '
        'dichtstbijzijnde veelvoud van 5 cm.</p>'
        '<div class="as-switcher" role="group" aria-label="Kies een weermodel">'
        + ''.join(choices) + ''.join(views) + '</div>'
        '<p class="as-foot">Ranges: P25–P75 (25e–75e percentiel) van de sneeuwval '
        'binnen de regio op de gekozen hoogte (±100 m), met afzonderlijke '
        'afronding naar de dichtstbijzijnde 5 cm. '
        '<strong>Totaal</strong>: P25–P75 na cumulatie per rastercel over de getoonde '
        'voorspellingsperiode; een † betekent dat alleen een indicatieve som '
        'van dagranges beschikbaar was. '
        'Een * duidt een gedeeltelijke kalenderdag aan; '
        '– betekent onvoldoende gegevens, niet 0 cm. '
        'De dagwaarden zijn bij kaartintervallen rond middernacht naar tijdsduur verdeeld. '
        'Regiogrenzen zijn indicatief; Ticino valt niet opnieuw onder Centraal-Zwitserland of de Lombardische Alpen.</p>'
        '</div></section>'
    )

# Legacy website controls may still contain an ICON-CH2 navigation entry,
# since run_forecast.py itself is not changed in the user's repository.
# This script hides the obsolete button/tab without changing other models.
JS_HIDE_CH2 = r"""(() => {
  const match = /\bICON[\s_-]*CH2\b/i;
  const selector = 'button,a,[role="tab"],option,[data-model]';
  function hide() {
    for (const el of document.querySelectorAll(selector)) {
      if (el.closest('#alpine-snow-tables')) continue;
      const attr = [el.getAttribute('data-model'),el.getAttribute('href'),el.getAttribute('aria-controls'),el.getAttribute('id')].filter(Boolean).join(' ');
      const label = (el.textContent||'').trim();
      if (match.test(label) || /icon[-_]?ch2/i.test(attr)) {
        if (el.tagName==='OPTION') el.remove();
        else if (el.dataset.ch2Disabled !== '1') {
          el.dataset.ch2Disabled='1';
          el.style.setProperty('display','none','important');
        }
      }
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', hide);
  else hide();
  const obs = new MutationObserver(hide);
  obs.observe(document.documentElement,{childList:true,subtree:true});
})();
"""


def publish_site(summary, site=SITE, *, mid_summary=None):
    """Publish snow tables in their own fifth TOP-LEVEL website tab.

    The three existing main tabs are for maps only. This function modifies
    the generated index.html, not run_forecast.py or any numerical model.
    The site's selectModel() JavaScript already drives tab selection; extend
    its list to include a fourth panel instead of placing a visible section
    outside the panels (the cause of the old repeated table display).
    """
    site.mkdir(parents=True, exist_ok=True)
    (site / "regional_snowfall.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if mid_summary is not None:
        (site / "regional_snowfall_middelgebergtes.json").write_text(
            json.dumps(mid_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (site / "hide_icon_ch2.js").write_text(JS_HIDE_CH2, encoding="utf-8")

    index = site / "index.html"
    if not index.exists():
        raise FileNotFoundError(f"Websitebestand ontbreekt: {index}")
    page = index.read_text(encoding="utf-8")

    if 'id="tab-tables"' not in page:
        # The runner is patched by enable_alpine_capture.py to use just
        # Hybrid / ECMWF / ICON-D2. Two JavaScript arrays must be extended:
        # one for validating the selected tab and one for toggling panels.
        existing = "['hybrid','ecmwf','icon_d2','gfs','icon_eu']"
        updated = "['hybrid','ecmwf','icon_d2','gfs','icon_eu','tables']"
        instances = page.count(existing)
        if instances != 2:
            raise RuntimeError(
                'Kan website-tabs niet veilig uitbreiden: '
                f'verwacht 2 modelkeuzelijsten, gevonden {instances}. '
                'Controleer of enable_alpine_capture.py eerst is uitgevoerd.'
            )
        if page.count('</nav>') != 1:
            raise RuntimeError(
                'Kan Sneeuwtabellen-tabblad niet invoegen: '
                'geen unieke afsluiting van de modelnavigatie gevonden'
            )
        if 'id="panel-hybrid"' not in page:
            raise RuntimeError('Hybrid-paneel niet gevonden in website-HTML')

        # Make the fourth tab exactly like the three existing main tabs.
        button = (
            '<button type="button" id="tab-tables" class="tab" role="tab" '
            'aria-controls="panel-tables" aria-selected="false" '
            'data-model="tables">❄️ Sneeuwtabellen</button>'
        )
        table_sections = render_table_section(summary)
        if mid_summary is not None:
            table_sections = ('<nav aria-label="Kies berggebied" style="display:flex;gap:16px;flex-wrap:wrap;padding:8px 16px">'
                              '<button type="button" class="tab" onclick="document.getElementById(\'alpine-snow-tables\').scrollIntoView({block:\'start\'})">Alpen</button>'
                              '<button type="button" class="tab" onclick="document.getElementById(\'mid-snow-tables\').scrollIntoView({block:\'start\'})">Middelgebergtes</button>'
                              '</nav>' + table_sections + render_table_section(mid_summary))
        panel = (
            '<div id="panel-tables" class="snow-table-panel" role="tabpanel" '
            'aria-labelledby="tab-tables" hidden>\n'
            + table_sections + '\n</div>\n'
        )
        # Important: no tables under individual map panels.
        page = page.replace('</nav>', button + '\n</nav>\n' + panel, 1)
        page = page.replace(existing, updated)

        # Hidden must override any author styles; the old page's stale-map
        # check targets .model-panel, so exclude this dedicated data panel.
        css = HTML_STYLES + '\n<style>#panel-tables[hidden]{display:none!important}</style>\n'
        if mid_summary is not None:
            # Reuse the same visual style but scope all selectors and controls.
            mid_css = HTML_STYLES.replace('#alpine-snow-tables', '#mid-snow-tables').replace('#as-', '#mid-as-')
            mid_selectors = "\n".join(
                f'#mid-snow-tables #mid-as-height-{model}-{alt}:checked ~ .as-height-view-{model}-{alt}{{display:block}}'
                for model in MID_MODELS for alt in MID_ALTITUDES)
            css += mid_css.replace('</style>', mid_selectors + '\n</style>')
        if '</head>' in page:
            page = page.replace('</head>', css + '</head>', 1)
        else:
            page = css + page
        scripts = (
            '<script src="hide_icon_ch2.js" defer></script>\n'
        )
        if '</body>' in page:
            page = page.replace('</body>', scripts + '</body>', 1)
        else:
            page += scripts
        index.write_text(page, encoding="utf-8")

    # Keep old disabled-model status consistent when present.
    status_file = site / "status.json"
    if status_file.is_file():
        try:
            status = json.loads(status_file.read_text(encoding="utf-8"))
            if "icon_ch2" in status.get("models", {}):
                status["models"]["icon_ch2"]["status"] = "disabled"
                status["models"]["icon_ch2"]["map_count"] = 0
                status_file.write_text(
                    json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, ValueError, TypeError) as exc:
            print(f'::warning::ICON-CH2 status metadata not updated: {exc}', flush=True)
    return len(summary["regions"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "self-test"))
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        return
    now = datetime.now(timezone.utc)
    summary = build_summary(now)
    mid_summary = build_summary(now, area="full")
    available = summary["available_day_indices"]
    print("Alpen-tabellen: numerieke velden per model:", summary["models_found"], flush=True)
    print("Alpen-tabellen: beschikbare dagen per model:",
          {m: [summary["dates"][i] for i in indices] for m, indices in available.items()},
          flush=True)
    # Different model snapshots must stay separate even when rounded 5-cm
    # ranges happen to coincide. Log a concrete example for diagnostics.
    for model in MODEL_LABELS:
        example = next((
            (reg["name"], altitude, summary["dates"][i], cell["range_cm"])
            for reg in summary["regions"]
            for altitude in ALTITUDES
            for i in available.get(model, [])
            for cell in [summary["data"][model][reg["id"]][str(altitude)][i]]
            if cell.get("available")
        ), None)
        print(f"Alpen-tabellen: voorbeeld {model}: {example}", flush=True)
    if not any(available.values()) and not any(mid_summary["available_day_indices"].values()):
        raise SystemExit(
            'ERROR: geen enkele beschikbare dag met echte sneeuwvelden! '
            'De website wordt niet overschreven met lege tabellen. '
            'Controleer de regels die beginnen met "Alpen tabel:" in de model-log.'
        )
    nr = publish_site(summary, mid_summary=mid_summary)
    print('Middelgebergtes: beschikbare dagen per model:',
          {m: [mid_summary['dates'][i] for i in indices]
           for m, indices in mid_summary['available_day_indices'].items()}, flush=True)
    print(f"Alpen-tabellen: {nr} regio's; modellen met gegevens: "
          + ", ".join(m for m, dates in available.items() if dates), flush=True)


def self_test():
    from tempfile import TemporaryDirectory
    global CACHE
    assert point_inside_polygon(np.array([7.5]), np.array([46.2]), REGIONS[2][2])[0]
    assert not point_inside_polygon(np.array([13.5]), np.array([46.2]), REGIONS[2][2])[0]
    # Realistic Swiss north/south grouping, with Ticino excluded from overlaps.
    ticino = REGION_POLYGONS["ticino"]
    central = REGION_POLYGONS["central_ch"]
    assert point_inside_polygon(np.array([8.95]), np.array([46.19]), ticino)[0]  # Bellinzona
    assert point_inside_polygon(np.array([8.60]), np.array([46.53]), ticino)[0]  # Airolo
    assert point_inside_polygon(np.array([8.42]), np.array([46.82]), central)[0]  # Engelberg
    assert region_pixel_mask(np.array([8.95]), np.array([46.19]), "ticino", ticino)[0]
    assert not region_pixel_mask(np.array([8.95]), np.array([46.19]), "lombardy", REGION_POLYGONS["lombardy"])[0]
    assert not region_pixel_mask(np.array([8.60]), np.array([46.53]), "central_ch", central)[0]

    # Regression: no shared pixel between Berner Oberland and Central Swiss north.
    bern = REGION_POLYGONS["bern"]
    sx, sy = np.meshgrid(np.linspace(7.8, 8.8, 301),
                         np.linspace(46.35, 47.15, 241))
    bern_mask = region_pixel_mask(sx, sy, "bern", bern)
    central_mask = region_pixel_mask(sx, sy, "central_ch", central)
    assert bern_mask.any() and central_mask.any()
    assert not np.any(bern_mask & central_mask), "Bern/Central overlap detected"
    def belongs(lon, lat, rid):
        return bool(region_pixel_mask(np.array([lon]), np.array([lat]),
                                      rid, REGION_POLYGONS[rid])[0])
    assert belongs(8.186, 46.728, "bern")  # Meiringen
    assert not belongs(8.186, 46.728, "central_ch")
    assert belongs(8.342, 46.562, "bern")  # Grimselpass
    assert belongs(8.406, 46.820, "central_ch")  # Engelberg
    assert not belongs(8.406, 46.820, "bern")
    assert belongs(8.437, 46.772, "central_ch")  # Titlis
    print('Alpen-tabellen: Berner Oberland / Centraal-Zwitserland zonder dubbele pixels OK')
    assert np.percentile(np.arange(101), (25,75)).tolist() == [25., 75.]

    assert ALTITUDES == (1000, 1500, 2000, 2500, 3000)
    assert _range_text(11, 19) == '10–20'
    assert _range_text(3.8, 17.0) == '5–15'
    assert _range_text(2.5, 17.5) == '5–20'
    assert _range_text(12.0, 12.0) == '10'
    assert _range_text(56.0, 84.0) == '55–85'
    assert _range_text(4.0, float('nan')) == '–'
    assert _range_text(0, 0.5) == '0'
    assert _coordinates(np.arange(100), np.arange(60), (60, 100)) is None

    # Direct numerical capture: ensure both quantiles and pixel vectors exist.
    with TemporaryDirectory() as td:
        old_cache = CACHE
        CACHE = Path(td) / 'capture'
        DEM_REGISTRY.clear()
        lon = np.linspace(5.0, 16.8, 590)
        lat = np.linspace(43.6, 49.0, 270)
        dem = np.full((lat.size, lon.size), 3000., dtype='float32')
        assert register_dem(lon, lat, dem)
        snow = np.full(dem.shape, 15., dtype='float32')
        run = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
        assert capture_numeric_field(snow, lon, lat, 'alps', run, 0, 24, 'ecmwf')
        files = list(CACHE.glob('*.json'))
        assert len(files) == 1
        record = json.loads(files[0].read_text())
        assert record['statistics']['dolomites']['3000']['q25'] == 15.0
        assert record['statistics']['dolomites']['3000']['q75'] == 15.0
        assert (CACHE / record['pixel_file']).exists()
        vectors = _pixel_vectors(str(CACHE / record['pixel_file']), 'dolomites_3000')
        assert vectors is not None and len(vectors[0]) >= MIN_PIXELS
        CACHE = old_cache
        DEM_REGISTRY.clear()
    print('Alpen-tabellen: vijf hoogtes, P25-P75 en Ticino-rasterbijlagen OK')

    # Per-model horizons: 48h can touch 3 different dates.
    with TemporaryDirectory() as td:
        old_cache = CACHE
        CACHE = Path(td) / 'synthetic'
        CACHE.mkdir()
        run = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
        local_today = run.astimezone(LOCAL_TZ).date()
        for model, days in (('hybrid', 3), ('icon_d2', 3), ('ecmwf', 7)):
            for n in range(days):
                a = datetime.combine(local_today + timedelta(days=n),
                                     clocktime.min, tzinfo=LOCAL_TZ).astimezone(timezone.utc)
                b = datetime.combine(local_today + timedelta(days=n+1),
                                     clocktime.min, tzinfo=LOCAL_TZ).astimezone(timezone.utc)
                low = {'hybrid': 10., 'icon_d2': 5., 'ecmwf': 25.}[model]
                row = {'model': model, 'run_utc': run.isoformat(),
                       'start_utc': a.isoformat(), 'end_utc': b.isoformat(),
                       'file': f'{model}_{n}.png',
                       'statistics': {'dolomites': {str(alt): {
                           'q25': low, 'median': low+5., 'q75': low+10.,
                           'pixels': 200} for alt in ALTITUDES}}}
                (CACHE / f'{model}_{n}.json').write_text(json.dumps(row))
        summary = build_summary(datetime(2026, 11, 20, 17, tzinfo=timezone.utc))
        for model, expected in (('hybrid', 3), ('icon_d2', 3), ('ecmwf', 7)):
            assert len(summary['available_day_indices'][model]) == expected
        assert summary['dates'][2] == '2026-11-22'
        assert summary['data']['icon_d2']['dolomites']['3000'][2]['available']
        assert summary['totals']['icon_d2']['dolomites']['3000']['day_count'] == 3
        assert summary['totals']['icon_d2']['dolomites']['3000']['method'].startswith('indicative_')
        assert summary['totals']['hybrid']['dolomites']['1500']['range_cm'] == '30–60'
        assert summary['totals']['ecmwf']['dolomites']['1500']['range_cm'] == '175–245'

        # Build and verify 4th main tab + radio buttons at BOTH levels.
        site = Path(td) / 'site'
        site.mkdir()
        original_page = ("""<!doctype html><html><head><title>Snow maps</title></head>
<body><main><nav class="tabs" role="tablist">
<button id="tab-hybrid" data-model="hybrid">Hybrid</button>
<button id="tab-ecmwf" data-model="ecmwf">ECMWF</button>
<button id="tab-icon_d2" data-model="icon_d2">ICON-D2</button>
<button id="tab-gfs" data-model="gfs">GFS</button>
<button id="tab-icon_eu" data-model="icon_eu">ICON-EU</button>
</nav>
<div id="panel-hybrid" class="model-panel">Hybrid Maps</div>
<div id="panel-ecmwf" class="model-panel" hidden>ECMWF Maps</div>
<div id="panel-icon_d2" class="model-panel" hidden>ICON-D2 Maps</div>
<div id="panel-gfs" class="model-panel" hidden>GFS Maps</div>
<div id="panel-icon_eu" class="model-panel" hidden>ICON-EU Maps</div>
</main><script>
function selectModel(model) {
  if (!['hybrid','ecmwf','icon_d2','gfs','icon_eu'].includes(model)) model='hybrid';
  for (const key of ['hybrid','ecmwf','icon_d2','gfs','icon_eu']) {
    document.getElementById('panel-'+key).hidden = key !== model;
    document.getElementById('tab-'+key).setAttribute('aria-selected',String(key===model));
  }
}
</script></body></html>""")
        (site / 'index.html').write_text(original_page, encoding='utf-8')
        publish_site(summary, site)
        page = (site / 'index.html').read_text(encoding='utf-8')
        assert page.count('id="tab-tables"') == 1
        assert page.count('id="panel-tables"') == 1
        assert page.count('id="as-choice-hybrid"') == 1
        assert page.count('id="as-choice-icon_d2"') == 1
        assert page.count('id="as-choice-ecmwf"') == 1
        assert page.count('class="as-total"') == 15
        assert page.count('class="as-height-radio"') == 15
        assert page.count('data-altitude="2500"') == 3
        assert page.count('data-altitude="3000"') == 3
        assert '#as-height-icon_d2-3000:checked ~ .as-height-view-icon_d2-3000' in page
        assert 'zo 22/11' in page
        assert 'P25–P75' in page
        assert 'Hybrid Maps' in page and 'ICON-D2 Maps' in page
        publish_site(summary, site)
        assert (site / 'index.html').read_text().count('id="tab-tables"') == 1
        assert (site / 'regional_snowfall.json').is_file()
        CACHE = old_cache
    print('Alpen-tabellen: 3/3/7 kalenderdagen, vijf hoogtekeuzes, vierde tab OK')

    # Different models may each cover just part of Friday/Sunday. The total
    # must cumulate EACH GRID CELL before taking spatial P25/P75, rather than
    # summing two independent daily quantiles.
    with TemporaryDirectory() as td:
        old_cache = CACHE
        CACHE = Path(td) / 'exact_total'
        DEM_REGISTRY.clear()
        lon = np.linspace(5., 16.8, 590)
        lat = np.linspace(43.6, 49.0, 270)
        dem = np.full((len(lat), len(lon)), 2000., dtype='float32')
        assert register_dem(lon, lat, dem)
        # Highly anticorrelated snowfall: both pixels receive 30 cm TOTAL.
        first_field = np.broadcast_to(
            np.where(lon[None, :] < 12.0, 5., 25.), dem.shape).astype('float32')
        second_field = 30. - first_field
        run = datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
        assert capture_numeric_field(first_field, lon, lat, 'alps', run, 0, 24, 'icon_d2')
        assert capture_numeric_field(second_field, lon, lat, 'alps', run, 24, 48, 'icon_d2')
        check = build_summary(datetime(2026, 11, 20, 16, tzinfo=timezone.utc))
        observed = [check['dates'][i] for i in check['available_day_indices']['icon_d2']]
        assert observed == ['2026-11-20','2026-11-21','2026-11-22'], observed
        total = check['totals']['icon_d2']['dolomites']['2000']
        assert total['method'] == 'p25_p75_of_pixelwise_cumulative_snow', total
        assert (total['low_cm'], total['high_cm']) == (30.0, 30.0), total
        assert total['coverage_hours'] == 48.0, total
        assert total['partial'] is True
        CACHE = old_cache
        DEM_REGISTRY.clear()
    print('Alpen-tabellen: echte cumulatieve raster-P25-P75 en zondag getest')
    print('Alpen-tabellen: dag- en totaalranges afgerond op dichtstbijzijnde 5 cm OK')
    test_middelgebergtes()
    print('Alpen- en middelgebergte-tabellen self-test OK')


def test_middelgebergtes():
    """Offline regression: full DEM capture, 1-cm precision, isolated tables,
    correct pixelwise period sums and complete area-aware bundle inputs."""
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from weather_regions import RESORTS, REGION_EXTENTS
    from weather_cache import _validate_snapshots
    global CACHE
    markers = {name: (lon, lat) for name, lon, lat in RESORTS['full']}
    assert 'Botrange' in markers and 'Ovifat' not in markers
    for rid, marker in [('ardennes', 'Botrange'), ('ardennes', 'Baraque de Fraiture'),
                        ('sauerland', 'Winterberg'), ('vosges', 'La Bresse'),
                        ('black_forest', 'Feldberg')]:
        lon, lat = markers[marker]
        assert region_pixel_mask(np.array([lon]), np.array([lat]), rid, REGION_POLYGONS[rid])[0], marker
    assert _range_text(0.6, 2.4, 1) == '1–2'
    assert _range_text(0.6, 2.4) == '0'
    with TemporaryDirectory() as td:
        old_cache = CACHE
        CACHE = Path(td) / 'snapshots'
        DEM_REGISTRY.clear()
        try:
            w, e, s, n = REGION_EXTENTS['full']
            lon, lat = np.linspace(w, e, 301), np.linspace(s, n, 272)
            X, Y = np.meshgrid(lon, lat)
            dem = np.full(X.shape, 600., dtype=np.float32)
            run = datetime(2026, 11, 20, 23, tzinfo=timezone.utc)
            windows = [(0,24), (24,48)]
            # Test the real capture wrapper, not a reconstructed PNG or a
            # direct mock of its snapshot output. A rain value of 0.0 is valid.
            ns = {'__file__': 'SnowDays_ECMWF.py', 'FILE_PREFIX': 'ecmwf',
                  'load_dem': lambda: (lon, lat, dem),
                  'plot_snowfall': lambda data,x,y,extent,area,run,start,end,rain=None,total=False: None}
            install_module_capture(ns)
            ns['load_dem']()
            first = np.where(X < 5.5, 1., 3.).astype(np.float32)
            ns['plot_snowfall'](first,lon,lat,(w,e,s,n),'full',run,0,24,0.)
            ns['plot_snowfall'](4.-first,lon,lat,(w,e,s,n),'full',run,24,48,0.)
            # Ground snow and cumulative maps must not become daily snapshots.
            ns['plot_snowfall'](first,lon,lat,(w,e,s,n),'full',run,0,48,None)
            ns['plot_snowfall'](first,lon,lat,(w,e,s,n),'full',run,0,48,0.,True)
            for a,b in windows:
                assert capture_numeric_field(np.full(X.shape, 0.8),lon,lat,'full',run,a,b,'gfs')
            assert not capture_numeric_field(first,lon,lat,'full',run,0,24,'hybrid')
            assert not capture_numeric_field(first,lon,lat,'alps_west',run,0,24,'ecmwf')
            assert len(list(CACHE.glob('*.json'))) == 4
            assert _validate_snapshots(CACHE,'ecmwf',run,windows,('full',))
            assert not _validate_snapshots(CACHE,'ecmwf',run,windows,('alps','full'))
            # Add two Alpine snapshots with the same run and day windows.
            # The two geographic series must remain independent.
            ax, ay = np.linspace(5.,16.8,295),np.linspace(43.6,49.,135)
            az = np.full((len(ay),len(ax)),1500.)
            assert register_dem(ax,ay,az)
            for a,b in windows:
                assert capture_numeric_field(np.full(az.shape, 20.),ax,ay,'alps',run,a,b,'ecmwf')
            assert _validate_snapshots(CACHE,'ecmwf',run,windows,('alps','full'))
            alpine = build_summary(run)
            mid = build_summary(run, area='full')
            assert len(alpine['regions']) == 16 and len(mid['regions']) == 4
            assert set(mid['model_labels']) == {'ecmwf','gfs','icon_eu'}
            assert mid['altitudes_m'] == list(MID_ALTITUDES)
            assert mid['models_found'] == {'ecmwf': 2, 'gfs': 2, 'icon_eu': 0}
            assert alpine['models_found']['ecmwf'] == 2 and alpine['models_found']['gfs'] == 0
            assert mid['data']['ecmwf']['ardennes']['600'][0]['range_cm'] == '1–3'
            assert mid['data']['gfs']['ardennes']['600'][0]['range_cm'] == '1'
            assert not mid['data']['ecmwf']['ardennes']['1400'][0]['available']
            total = mid['totals']['ecmwf']['ardennes']['600']
            assert total['range_cm'] == '4' and total['method'] == 'p25_p75_of_pixelwise_cumulative_snow', total
            assert mid['totals']['gfs']['ardennes']['600']['range_cm'] == '2'
            assert alpine['totals']['ecmwf']['dolomites']['1500']['range_cm'] == '40'
            site = Path(td) / 'site'
            site.mkdir()
            (site/'index.html').write_text(
                '<html><head></head><body><nav></nav><div id="panel-hybrid"></div>'
                "<script>const x=['hybrid','ecmwf','icon_d2','gfs','icon_eu'];"
                "const y=['hybrid','ecmwf','icon_d2','gfs','icon_eu'];</script></body></html>")
            assert publish_site(alpine, site, mid_summary=mid) == 16
            from html.parser import HTMLParser
            class IDs(HTMLParser):
                def __init__(self): super().__init__(); self.ids=[]
                def handle_starttag(self,tag,attrs):
                    value=dict(attrs).get('id')
                    if value: self.ids.append(value)
            page = (site/'index.html').read_text()
            parser = IDs(); parser.feed(page)
            assert len(parser.ids) == len(set(parser.ids))
            assert 'id="mid-snow-tables"' in page and 'id="alpine-snow-tables"' in page
            assert 'id="mid-as-choice-gfs"' in page and 'id="mid-as-choice-hybrid"' not in page
            assert '#mid-as-height-gfs-1400:checked ~ .as-height-view-gfs-1400' in page
            assert 'id="mid-as-height-ecmwf-600" value="600" checked' in page
            assert 'name="mid-as-active-model"' in page and 'name="as-active-model"' in page
            assert json.loads((site/'regional_snowfall_middelgebergtes.json').read_text()) == mid
            assert json.loads((site/'regional_snowfall.json').read_text()) == alpine
            assert publish_site(alpine,site,mid_summary=mid)==16
            assert (site/'index.html').read_text().count('id="mid-snow-tables"')==1
            # Lose a full-domain snapshot: Alpine data alone cannot validate
            # the complete cached forecast bundle.
            next(CACHE.glob('ecmwf_sneeuwval_full_*.json')).unlink()
            assert not _validate_snapshots(CACHE,'ecmwf',run,windows,('alps','full'))
        finally:
            CACHE = old_cache
            DEM_REGISTRY.clear()
    print('Middelgebergtes: four regions, independent model/height controls, exact cumulative totals, 1 cm rounding, Botrange and complete cache inputs OK')


if __name__ == "__main__":
    main()
