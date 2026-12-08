"""Cloud runner: Hybrid + ECMWF + ICON-D2 + GFS -> GitHub Pages.

Runs the original science scripts in an isolated HOME, never uploads GRIB/NetCDF
or intermediate arrays. Every publish is a new self-contained website; verified model-run/window cache hits are reused, never stale fallback after a failure.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from html import escape
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from weather_cache import cache_root, map_files, clear_snapshots, prune
from weather_regions import REGION_NAMES

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "_run"
MAPS = WORK / "maps"
SITE = ROOT / "site"
SOURCES = (
    "SnowHybrid.py", "SnowDays_AROME.py", "SnowDays_AROME-AT.py",
    "SnowDays_ICON-CH1.py", "SnowDays_ICON-CH2.py",
    "SnowDays_ICON-D2.py", "SnowDays_ECMWF.py", "run_ecmwf.py",
    "SnowAll_ICON-D2.py", "run_icon_d2.py", "icon_d2_temperature.py",
    "SnowDays_GFS.py", "run_gfs.py", "dwd_icon_native.py",
    "SnowDays_ICON_EU.py", "run_icon_eu.py",
    "weather_regions.py", "map_style_reference.py", "snow_dark_adapter.py",
    "icon_d2_snow_detail.py",
    "alpine_snow_tables.py", "enable_alpine_capture.py", "weather_cache.py",
)
MODELS = ("hybrid", "ecmwf", "icon_d2", "gfs", "icon_eu")
MODEL_NAMES = {
    "hybrid": "Hybrid Model", "ecmwf": "ECMWF Model",
    "icon_d2": "ICON-D2 Model", "gfs": "GFS Model", "icon_eu": "ICON-EU Model"
}
GROUPS = (
    "Sneeuwval per dag", "Cumulatieve sneeuwval", "Nieuwe sneeuw op de grond",
    "Sneeuwgrens", "Vorstgrens", "Temperatuur 1500 m", "Temperatuur 2000 m", "Temperatuur 3000 m",
    "Kans op sneeuw", "Modelonenigheid",
)


def ensure_logo(tmp_home: Path) -> None:
    """Use the owner's logo or an unbranded fallback for both model panels."""
    target = tmp_home / "logo-sneeuwhoogte.png"
    original = ROOT / "logo-sneeuwhoogte.png"
    if original.is_file():
        shutil.copy2(original, target)
        print("Logo: original logo-sneeuwhoogte.png", flush=True)
        return

    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGBA", (420, 112), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 2, 418, 109), radius=16, fill=(16, 57, 108, 235))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 47)
    except OSError:
        font = ImageFont.load_default()
    draw.text((18, 27), "SNEEUW", font=font, fill="white")
    image.save(target)
    print("Logo: generic SNEEUW placeholder; upload your own if desired", flush=True)


def map_group(name: str) -> str:
    stem = name.lower()
    if "temperatuur_1500m" in stem:
        return "Temperatuur 1500 m"
    if "temperatuur_2000m" in stem:
        return "Temperatuur 2000 m"
    if "temperatuur_3000m" in stem:
        return "Temperatuur 3000 m"
    if "vorstgrens" in stem:
        return "Vorstgrens"
    if "sneeuwgrens" in stem:
        return "Sneeuwgrens"
    if "kans" in stem:
        return "Kans op sneeuw"
    if "onenigheid" in stem:
        return "Modelonenigheid"
    if "grond" in stem:
        return "Nieuwe sneeuw op de grond"
    if "cumulatief" in stem:
        return "Cumulatieve sneeuwval"
    return "Sneeuwval per dag"


def display_title(name: str) -> str:
    """Friendly times in Belgium/Swiss local time; model timestamps stay UTC."""
    from zoneinfo import ZoneInfo

    stem = Path(name).stem
    match = re.search(r"_(alps_west|alps_east|alps|full)_(\d{8})_(\d{2})z_f(\d{3})(?:-(\d{3}))?", stem)
    if not match:
        return stem.replace("_", " ")
    area, ymd, hour, start, end = match.groups()
    region = "West-Europa" if area == "full" and stem.startswith("icon_d2_") else REGION_NAMES.get(area, area)
    run = datetime.strptime(ymd + hour, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    tz = ZoneInfo("Europe/Brussels")
    days = ("ma", "di", "wo", "do", "vr", "za", "zo")

    def label(dt):
        local = dt.astimezone(tz)
        return f"{days[local.weekday()]} {local:%d/%m %H:%M}"

    if end is None:
        return f"{region} · {label(run + timedelta(hours=int(start)))}"
    return (f"{region} · {label(run + timedelta(hours=int(start)))} "
            f"- {label(run + timedelta(hours=int(end)))}")


def map_region(name: str) -> str:
    match = re.search(r"_(alps_west|alps_east|alps|full)_\d{8}_\d{2}z", name)
    return match.group(1) if match else "alps"


def collect_models(errors: dict[str, str]) -> dict[str, dict]:
    """Validate each run separately before copying any maps to the site."""
    output = {}
    for model in MODELS:
        folder = MAPS / model
        images = sorted(
            p for p in map_files(folder)
            if p.is_file() and p.stat().st_size > 100
        )
        meta_path = folder / "forecast_metadata.json"
        meta = {}
        reason = errors.get(model)
        if reason is None:
            if not meta_path.is_file():
                reason = "Ontbrekende forecast-metadata"
            else:
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    reason = f"Metadata onleesbaar: {exc}"
        if reason is None and not images:
            reason = "Geen nieuwe kaarten gegenereerd"
        if reason is None and int(meta.get("map_count", -1)) != len(images):
            reason = f"Aantal kaarten ({len(images)}) wijkt af van model-uitvoer"
        output[model] = {
            "available": reason is None,
            "error": reason,
            "metadata": meta if reason is None else {},
            "images": images if reason is None else [],
        }
    return output


def make_site(errors: dict[str, str] | None = None) -> str:
    """Publish five independent model tabs (or explicit error panels)."""
    errors = errors or {}
    results = collect_models(errors)
    if SITE.exists():
        shutil.rmtree(SITE)
    SITE.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)

    # PNG is the production default. Copy only once. Never publish model
    # or numerical cache files. Retain the proven size fallback.
    from PIL import Image
    total_bytes=sum(p.stat().st_size for m in results.values() for p in m['images'])
    compact=total_bytes>650_000_000
    print(f'Publishing maps: {total_bytes/1e6:.1f} MB; compact={compact}',flush=True)
    for model,result in results.items():
        if not result['available']: continue
        destination=SITE/'maps'/model; destination.mkdir(parents=True,exist_ok=True)
        for source in result['images']:
            target=destination/source.name
            if compact:
                # Size fallback only. Preserve full dimensions and labels.
                # WebP quality 92 avoids 256-colour palette quantization.
                with Image.open(source) as im:
                    rgb=im.convert('RGB')
                    if source.suffix=='.webp':
                        rgb.save(target,format='WEBP',quality=92,method=3)
                    else:
                        rgb.quantize(colors=256,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE).save(target,optimize=True)
            else:
                shutil.copy2(source,target)
    total_bytes=sum(p.stat().st_size for model in MODELS for p in map_files(SITE/'maps'/model))
    if total_bytes>750_000_000:
        for model in sorted(MODELS,key=lambda m:(m=="icon_eu",sum(p.stat().st_size for p in map_files(SITE/'maps'/m))),reverse=True):
            if total_bytes<=750_000_000: break
            dest=SITE/'maps'/model
            size=sum(p.stat().st_size for p in map_files(dest))
            if not size: continue
            shutil.rmtree(dest);total_bytes-=size
            results[model].update(available=False,error='Site size limit exceeded; lower model DPI',images=[],metadata={})
    # A failed/missing model must not contribute misleading partial tables.
    for model,result in results.items():
        if not result['available']: clear_snapshots(model)

    successes = sum(int(r["available"]) for r in results.values())
    overall = "ok" if successes == len(MODELS) else "partial" if successes > 0 else "error"
    status = {
        "status": overall,
        "updated_utc": now.isoformat(timespec="seconds"),
        "fresh_until_utc": (now + timedelta(hours=6)).isoformat(timespec="seconds"),
        "models": {},
    }
    for model, result in results.items():
        meta = result["metadata"]
        status["models"][model] = {
            "status": "ok" if result["available"] else "error",
            "map_count": len(result["images"]),
            "error": result["error"],
            "forecast_start_utc": meta.get("forecast_start_utc"),
            "forecast_end_utc": meta.get("forecast_end_utc"),
            "model_runs_utc": meta.get("model_runs_utc", {}),
            "areas": meta.get("areas", ["alps"]),
            "days": meta.get("days"),
            "generated_utc": meta.get("generated_utc"),
            "snow_method": meta.get("snow_method"),
            "snow_grid_step_deg": meta.get("snow_grid_step_deg"),
        }
    (SITE / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")

    panels = []
    for model in MODELS:
        result = results[model]
        meta = result["metadata"]
        good = result["available"]
        if good:
            area_order = list(dict.fromkeys(map_region(p.name) for p in result['images']))
            area_order = [a for a in REGION_NAMES if a in area_order] + [a for a in area_order if a not in REGION_NAMES]
            groups = {a: {name: [] for name in GROUPS} for a in area_order}
            for source in result['images']:
                area = map_region(source.name)
                name = escape(source.name, quote=True)
                label = escape(display_title(source.name))
                url = f"maps/{model}/{name}"
                version = escape(str(meta.get("generated_utc") or now.isoformat()),quote=True)
                groups[area][map_group(source.name)].append(
                    f'<article class="map-card"><div class="map-frame">'
                    f'<a class="map-image-link" href="{url}" target="_blank" rel="noopener">'
                    f'<img loading="lazy" src="{url}?v={version}" alt="{label}"></a>'
                    f'</div><p>{label}</p></article>'
                )
            region_views = []
            for i, area in enumerate(area_order):
                section = ''.join(
                    f'<section class="map-group"><h2>{escape(group)}</h2>'
                    f'<div class="grid">{"".join(cards)}</div></section>'
                    for group,cards in groups[area].items() if cards
                )
                region_views.append(f'<div class="region-view" data-region="{area}" {"hidden" if i else ""}>{section}</div>')
            if len(area_order)>1:
                options=''.join(f'<option value="{a}">{escape(REGION_NAMES.get(a,a))}</option>' for a in area_order)
                toolbar=f'<div class="region-toolbar"><label for="region-{model}">Kaartgebied</label><select id="region-{model}" class="region-select">{options}</select><span>▲ Skigebied</span></div>'
            else:
                toolbar=''
            sections=toolbar+''.join(region_views)
            model_runs = meta.get("model_runs_utc", {})
            runs = ", ".join(
                f"{escape(name)}: {escape(str(timestamp).replace('T', ' ')[:16])} UTC"
                for name, timestamp in model_runs.items()
            )
            if model == "hybrid":
                intro = f"48 uur · {len(result['images'])} kaarten · {len(model_runs)} modellen"
            elif model in ("ecmwf", "gfs", "icon_eu"):
                regions = ", ".join(REGION_NAMES.get(a,a) for a in meta.get("areas", []))
                intro = f"{escape(str(meta.get('days', 7)))} dagen · {regions} · {len(result['images'])} kaarten"
            elif model == "icon_d2":
                regions = ", ".join(REGION_NAMES.get(a,a) for a in meta.get("areas", []))
                intro = (f"ICON-D2 · 48 uur · {regions} · {len(result['images'])} kaarten "
                         f"· sneeuw- en vorstgrens om de 6 uur")
                method=meta.get('snow_method')
                if method=='dem_downscaled':
                    intro += " · sneeuwval met DEM-downscaling"
                elif method=='native_snowfall':
                    intro += " · sneeuwval uit het DWD-modelveld"
            else:
                intro = MODEL_NAMES[model]
            generated = escape(str(meta.get('generated_utc','')).replace('T',' ')[:16])
            detail = f'<p class="detail">{runs}'+(f' · Kaarten berekend: {generated} UTC' if generated else '')+'</p>' if runs else ""
            markup = (
                f'<p class="panel-intro">{intro}</p>{detail}'
                f'<div class="model-status good">Actuele modelkaarten beschikbaar</div>'
                f'{sections}'
            )
        else:
            markup = (
                '<div class="model-status bad">Geen actuele kaarten voor dit model in deze verwerking. '
                'De vorige kaarten worden niet opnieuw getoond. '
                'Controleer de GitHub Actions-log.</div>'
            )
        panels.append(
            f'<div id="panel-{model}" class="model-panel" role="tabpanel" '
            f'aria-labelledby="tab-{model}" {"" if model == "hybrid" else "hidden"}>'
            f'{markup}</div>'
        )

    now_str = now.strftime("%d-%m-%Y %H:%M UTC")
    html = f'''<!doctype html>
<html lang="nl">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Cache-Control" content="no-cache, no-store, must-revalidate">
<title>Sneeuwhoogte · Hybrid, ECMWF, ICON-D2, ICON-EU & GFS</title>
<style>
:root {{ color-scheme:light; font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif; }}
* {{ box-sizing:border-box; }}
body {{ background:#f4f7fb; color:#16283d; margin:0; }}
header {{ color:white; padding:30px max(18px,calc((100vw - 1240px)/2)); background:linear-gradient(115deg,#10396c,#1a638a); }}
h1 {{ font-size:clamp(1.65rem,3vw,2.55rem); margin:0 0 8px; }}
header p {{ color:#dcecf9; margin:5px 0; }}
main {{ max-width:1240px; margin:0 auto; padding:22px 18px 60px; }}
.tabs {{ display:flex; flex-wrap:wrap; gap:10px; margin:4px 0 24px; }}
.tab {{ appearance:none; border:1px solid #c5d3e3; background:white; color:#25415b; font-weight:750; font-size:1rem; padding:13px 23px; border-radius:10px; cursor:pointer; }}
.tab:hover {{ background:#e8f0f9; }}
.tab[aria-selected="true"] {{ background:#10396c; color:white; border-color:#10396c; }}
.tab:focus-visible {{ outline:3px solid #3092c3; outline-offset:3px; }}
.model-panel[hidden],.map-group[hidden],.region-view[hidden] {{ display:none; }}
.panel-intro {{ font-size:1.08rem; font-weight:700; margin:0 0 4px; }}
.detail {{ margin:0 0 16px; color:#5d6d82; font-size:.85rem; line-height:1.6; }}
.model-status {{ padding:15px 18px; border-radius:9px; margin:18px 0; font-weight:650; }}
.model-status.good {{ background:#eaf6ef; color:#17633b; border:1px solid #b7dfc6; }}
.model-status.bad {{ background:#fff0ec; color:#8a3026; border:1px solid #e7b8b0; }}
h2 {{ font-size:1.2rem; margin:34px 0 15px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr)); gap:18px; }}
.map-card {{ background:white; border-radius:10px; overflow:hidden; border:1px solid #e0e7ef; box-shadow:0 1px 4px #0000000d; }}
.map-card img {{ display:block; width:100%; height:auto; }}
.map-frame {{ position:relative; }}
.map-image-link {{ display:block; }}
.region-toolbar {{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:12px 0;font-weight:700;}}
.region-select {{font:inherit;padding:10px;border:1px solid #c5d3e3;border-radius:8px;background:white;color:#25415b;}}
.region-toolbar span {{font-size:.8rem;color:#65758b;}}
.map-card p {{ padding:0 14px; font-size:.83rem; color:#516278; overflow-wrap:anywhere; }}
footer {{ max-width:1240px; margin:0 auto; color:#65758b; padding:0 18px 28px; font-size:.82rem; line-height:1.6; }}
@media(max-width:600px) {{ .tabs .tab {{ flex:1; min-width:140px; }} }}
</style>
</head>
<body>
<header><h1>Sneeuwverwachting Alpen &amp; West-Europa</h1>
<p>Hybride voorspelling, ECMWF, ICON-D2, ICON-EU en GFS als afzonderlijke modellen</p>
<p>Laatst verwerkt: {now_str}</p></header>
<main>
<nav class="tabs" role="tablist" aria-label="Kies het weermodel">
<button type="button" id="tab-hybrid" class="tab" role="tab" aria-controls="panel-hybrid" aria-selected="true" data-model="hybrid">Hybrid Model</button>
<button type="button" id="tab-ecmwf" class="tab" role="tab" aria-controls="panel-ecmwf" aria-selected="false" data-model="ecmwf">ECMWF Model</button>
<button type="button" id="tab-icon_d2" class="tab" role="tab" aria-controls="panel-icon_d2" aria-selected="false" data-model="icon_d2">ICON-D2 Model</button>
<button type="button" id="tab-gfs" class="tab" role="tab" aria-controls="panel-gfs" aria-selected="false" data-model="gfs">GFS Model</button>
<button type="button" id="tab-icon_eu" class="tab" role="tab" aria-controls="panel-icon_eu" aria-selected="false" data-model="icon_eu">ICON-EU Model</button>
</nav>
{''.join(panels)}
</main>
<footer>Experimentele sneeuwverwachting, geen officiële waarschuwing. Bronnen: Météo-France, GeoSphere Austria, MeteoSwiss, DWD, ECMWF en NOAA/NCEP (GFS). Controleer de modelrun en het actualiteitstijdstip.</footer>
<script>
function selectModel(model) {{
  if (!['hybrid','ecmwf','icon_d2','gfs','icon_eu'].includes(model)) model='hybrid';
  for (const key of ['hybrid','ecmwf','icon_d2','gfs','icon_eu']) {{
    document.getElementById('panel-'+key).hidden = key !== model;
    document.getElementById('tab-'+key).setAttribute('aria-selected', String(key === model));
  }}
  if (location.hash !== '#'+model) history.replaceState(null, '', '#'+model);
}}
for (const tab of document.querySelectorAll('button[data-model]')) {{
  tab.addEventListener('click', () => selectModel(tab.dataset.model));
}}
window.addEventListener('hashchange', () => selectModel(location.hash.slice(1)));
selectModel(location.hash.slice(1));
for (const select of document.querySelectorAll('.region-select')) {{
  select.addEventListener('change', () => {{
    const panel=select.closest('.model-panel');
    panel.querySelectorAll('.region-view').forEach(view => view.hidden = view.dataset.region !== select.value);
  }});
}}
const updated = Date.parse({json.dumps(now.isoformat())});
if (Date.now() - updated > 6*60*60*1000) {{
  for (const panel of document.querySelectorAll('.model-panel')) {{
    panel.querySelectorAll('.map-group').forEach(group => group.hidden = true);
    panel.querySelectorAll('.model-status.good').forEach(status => status.hidden = true);
    const msg = document.createElement('div');
    msg.className = 'model-status bad';
    msg.textContent = 'De laatste verwerking is ouder dan 6 uur. De kaarten worden verborgen tot een nieuwe update beschikbaar is.';
    panel.prepend(msg);
  }}
}}
</script>
</body></html>'''
    (SITE / "index.html").write_text(html, encoding="utf-8")
    print(
        f"Website: {overall}; " + ", ".join(
            f"{MODEL_NAMES[m]} {len(results[m]['images'])} maps" for m in MODELS
        ) + f"; total {total_bytes / 1e6:.1f} MB", flush=True,
    )
    return overall


def check_sources() -> None:
    missing = [name for name in SOURCES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Ontbrekende Python-bestanden: " + ", ".join(missing))

    for module_name in ("numpy", "matplotlib", "scipy", "requests", "xarray", "netCDF4", "eccodes", "cartopy", "cfgrib", "PIL"):
        importlib.import_module(module_name)
        print(f"  Dependency OK: {module_name}", flush=True)
    for path in sorted(ROOT.glob("SnowDays_*.py")):
        module_name = "check_" + path.stem.replace("-", "_")
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot import " + path.name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(f"  Model script OK: {path.name}", flush=True)
    for path in (ROOT / "SnowAll_ICON-D2.py", ROOT / "run_icon_d2.py", ROOT / "run_gfs.py", ROOT / "run_icon_eu.py"):
        spec = importlib.util.spec_from_file_location("check_" + path.stem.replace("-", "_"), path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot import " + path.name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(f"  Model script OK: {path.name}", flush=True)
    print("SOURCE AND DEPENDENCY CHECK OK (no downloads)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Only check sources and libraries")
    options = parser.parse_args()

    missing = [name for name in SOURCES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Ontbrekende bestanden: " + ", ".join(missing))
    if options.check:
        check_sources()
        return

    if WORK.exists():
        shutil.rmtree(WORK)
    if SITE.exists():
        shutil.rmtree(SITE)
    for folder in (MAPS / "hybrid", MAPS / "ecmwf", MAPS / "icon_d2", MAPS / "gfs", MAPS / "icon_eu", WORK / "home", WORK / "tmp", WORK / "matplotlib"):
        folder.mkdir(parents=True, exist_ok=True)
    errors: dict[str, str] = {}
    try:
        ensure_logo(WORK / "home")
        persistent=cache_root()
        if persistent is not None:
            persistent.mkdir(parents=True,exist_ok=True)
            (persistent/'data').mkdir(exist_ok=True)
            (persistent/'cartopy').mkdir(exist_ok=True)
            home_data=WORK/'home'/'Documents'/'SneeuwhoogteNL'/'data'
            home_data.parent.mkdir(parents=True,exist_ok=True)
            home_data.symlink_to(persistent/'data',target_is_directory=True)
        env = os.environ.copy()
        env.update({
            "HOME": str(WORK / "home"),
            "TMPDIR": str(WORK / "tmp"),
            "MPLCONFIGDIR": str(WORK / "matplotlib"),
            "XDG_CACHE_HOME": str(WORK / "cache"),
            "HYBRID_OUTPUT_DIR": str(MAPS / "hybrid"),
            "ECMWF_OUTPUT_DIR": str(MAPS / "ecmwf"),
            "ICON_D2_OUTPUT_DIR": str(MAPS / "icon_d2"),
            "GFS_OUTPUT_DIR": str(MAPS / "gfs"),
            "ICON_EU_OUTPUT_DIR": str(MAPS / "icon_eu"),
            "PYTHONUNBUFFERED": "1",
            "MPLBACKEND": "Agg",
        })
        if persistent is not None:
            env['XDG_DATA_HOME']=str(persistent/'cartopy')
        for model, script in (("hybrid", "SnowHybrid.py"), ("ecmwf", "run_ecmwf.py"),
                              ("icon_d2", "run_icon_d2.py"), ("gfs", "run_gfs.py"), ("icon_eu", "run_icon_eu.py")):
            print(f"\n=== RUNNING {MODEL_NAMES[model]} ===", flush=True)
            started=time.monotonic()
            clear_snapshots(model)
            try:
                timeout = 60 * float(env.get("ICON_EU_TIMEOUT_MINUTES", "25")) if model == "icon_eu" else None
                subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, env=env, check=True, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                errors[model] = f"{script} exceeded {exc.timeout/60:g} minutes"
                print(f"::warning::{MODEL_NAMES[model]} timed out; continuing publication", flush=True)
            except subprocess.CalledProcessError as exc:
                errors[model] = f"{script} returned exit code {exc.returncode}"
                print(f"ERROR: {MODEL_NAMES[model]} failed: {exc}", file=sys.stderr, flush=True)
            finally:
                print(f'TIMING {model}: {(time.monotonic()-started)/60:.1f} min',flush=True)
    except Exception as exc:
        for model in MODELS:
            errors.setdefault(model, f"{type(exc).__name__}: {exc}")
        print(f"RUNNER ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        try:
            started=time.monotonic()
            make_site(errors)
            print(f'TIMING website: {(time.monotonic()-started)/60:.1f} min',flush=True)
        finally:
            shutil.rmtree(WORK, ignore_errors=True)
            try:
                prune()
            except OSError as exc:
                print(f"::warning::Cache cleanup failed: {exc}",flush=True)
            print("Temporary working maps removed; bounded persistent cache retained when enabled.", flush=True)


if __name__ == "__main__":
    main()
