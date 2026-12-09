#!/usr/bin/env python3
"""First-pass winter snow-depth comparison: DWD ICON-D2 (Open-Meteo archive) vs S3M-Alps HS.

Sources:
  https://edp-portal.eurac.edu/discovery/S3M-Alps_HS
  https://open-meteo.com/en/docs/historical-forecast-api
  https://open-meteo.com/en/docs/dwd-api

This is a *model intercomparison*, not a validation against snow-station observations.

Usage:
  python validate_icon_d2_s3m.py --s3m-unit m
  python validate_icon_d2_s3m.py --s3m-unit m --dense
  python validate_icon_d2_s3m.py --self-test
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

# Points span the Swiss, Austrian and Italian Alps, ~600-2500 m a.s.l.
# All coordinates are indicative locations; actual ICON grid-cell center is used.
LOCATIONS = [
    ("Chamonix",           45.9237,  6.8694),
    ("Zermatt",            46.0207,  7.7491),
    ("Verbier",            46.0968,  7.2290),
    ("Bettmeralp",         46.3940,  8.0670),
    ("Grimselpass",        46.5610,  8.3370),
    ("Andermatt",          46.6357,  8.5940),
    ("Davos",              46.8054,  9.8360),
    ("Weissfluhjoch",      46.8288,  9.8078),
    ("St. Moritz",         46.4972,  9.8377),
    ("Engelberg",          46.8200,  8.4090),
    ("Lech am Arlberg",    47.2082, 10.1418),
    ("Kuehtai",            47.2138, 11.0161),
    ("Obergurgl",          46.8703, 11.0274),
    ("Soelden",            46.9656, 11.0076),
    ("Schladming",         47.3926, 13.6890),
    ("Kitzbuehel",         47.4461, 12.3922),
    ("Bormio",             46.4679, 10.3750),
    ("Cortina d'Ampezzo",  46.5377, 12.1357),
]

OPEN_METEO = "https://historical-forecast-api.open-meteo.com/v1/forecast"
STAC_URL = "https://stac.eurac.edu/"
COLLECTION = "S3M-Alps_HS"
# Fallback URL pattern explicitly documented by the Eurac data portal.
S3M_BUCKET = "https://eurac-eo.s3-eu-west-1.amazonaws.com/S3M-Alps_HS/"


def study_dates(dense: bool, december_window: bool = False) -> list[date]:
    if december_window:
        return [date(y, 12, d) for y in (2023, 2024, 2025) for d in (1, 5, 9, 13, 17, 21, 25)]
    months = (1, 2, 3, 4, 5, 12)
    days = (5, 15, 25) if dense else (15,)
    return [date(y, m, d) for y in (2024, 2025) for m in months for d in days]


def request_icon_day(session, when: date, *, model: str) -> dict:
    params = {
        "latitude": ",".join(str(loc[1]) for loc in LOCATIONS),
        "longitude": ",".join(str(loc[2]) for loc in LOCATIONS),
        "start_date": when.isoformat(),
        "end_date": when.isoformat(),
        "hourly": "snow_depth",
        "models": model,
        "timezone": "UTC",
        "elevation": "nan",  # no statistical downscaling; compare true model grid cell
        "cell_selection": "nearest",
    }
    r = session.get(OPEN_METEO, params=params, timeout=(20, 120))
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"Open-Meteo error: {data.get('reason')}")
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or len(data) != len(LOCATIONS):
        raise RuntimeError(f"Unexpected Open-Meteo response length: {len(data)}")
    result = {}
    for i, (name, _, _) in enumerate(LOCATIONS):
        datum = data[i]
        times = datum.get("hourly", {}).get("time", [])
        depths = datum.get("hourly", {}).get("snow_depth", [])
        unit = datum.get("hourly_units", {}).get("snow_depth", "")
        if unit not in ("m", "meter", "meters"):
            raise ValueError(f"Open-Meteo snow_depth units unexpectedly {unit!r}")
        hourly = dict(zip(times, depths))
        result[name] = {
            "icon_00_m": hourly.get(when.isoformat() + "T00:00"),
            "icon_12_m": hourly.get(when.isoformat() + "T12:00"),
            "icon_lat": float(datum["latitude"]),
            "icon_lon": float(datum["longitude"]),
            "icon_alt_m": float(datum.get("elevation", float("nan"))),
        }
    return result


def find_s3m_cog(catalog, when: date) -> tuple[str, str, dict]:
    start = when.isoformat() + "T00:00:00Z"
    end = when.isoformat() + "T23:59:59Z"
    search = catalog.search(collections=[COLLECTION], datetime=f"{start}/{end}", limit=20)
    items = list(search.items())
    if len(items) != 1:
        ids = [item.id for item in items]
        raise RuntimeError(f"Expected exactly one S3M item on {when}: got {len(items)}: {ids[:5]}")
    item = items[0]
    asset = item.assets.get(COLLECTION)
    if asset is None:
        candidates = [a for a in item.assets.values() if ".tif" in a.href.lower()]
        if len(candidates) != 1:
            raise RuntimeError(f"Cannot uniquely identify COG asset: {list(item.assets)}")
        asset = candidates[0]
    url = asset.get_absolute_href() or asset.href
    if url.startswith("s3://"):
        url = S3M_BUCKET + item.id + ".tif"
    if not url.startswith("https://"):
        url = S3M_BUCKET + item.id + ".tif"
    return item.id, url, asset.extra_fields


def unit_to_m(unit: str, band_tags: dict, raster_units: tuple, asset_fields: dict) -> float:
    if unit in ("m", "cm", "mm"):
        return {"m": 1.0, "cm": 0.01, "mm": 0.001}[unit]
    candidates = [*raster_units, band_tags.get("unit"), band_tags.get("units")]
    for band in asset_fields.get("raster:bands", []):
        candidates.extend([band.get("unit"), band.get("units")])
    for u in candidates:
        if u is None:
            continue
        s = str(u).lower().strip()
        if s in ("m", "metres", "meters", "metre", "meter"):
            return 1.0
        if s in ("cm", "centimeters", "centimetres"):
            return 0.01
        if s in ("mm", "millimeters", "millimetres"):
            return 0.001
    raise RuntimeError("S3M COG has no clear height unit. Re-run with --s3m-unit m, cm or mm after checking metadata.")


def nearby_s3m_samples(ds, lat: float, lon: float, spacing_m: float = 400.0, n: int = 5) -> np.ndarray:
    """Approximate 1.6 km square sampling footprint, rather than single 500m cell."""
    from pyproj import CRS, Transformer
    # Local azimuthal equidistant projection to take distances in metres around grid center.
    local = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs")
    transformer = Transformer.from_crs(local, ds.crs, always_xy=True)
    offsets = (np.arange(n) - (n - 1) / 2) * spacing_m
    coords = [transformer.transform(float(x), float(y)) for y in offsets for x in offsets]
    values = []
    for row in ds.sample(coords, indexes=1, masked=True):
        val = row[0]
        if not np.ma.is_masked(val) and np.isfinite(float(val)):
            values.append(float(val))
    return np.asarray(values, dtype=float)


def sample_s3m(url: str, icon: dict, unit: str, asset_fields: dict) -> dict:
    import rasterio
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
        GDAL_HTTP_MAX_RETRY="3",
    ):
        with rasterio.open(url) as ds:
            if ds.count < 1 or ds.crs is None:
                raise RuntimeError(f"Bad S3M raster metadata at {url}")
            factor = unit_to_m(unit, ds.tags(1), ds.units, asset_fields)
            results = {}
            for name, data in icon.items():
                values = nearby_s3m_samples(ds, data["icon_lat"], data["icon_lon"])
                if values.size < 10:
                    results[name] = {"s3m_m": float("nan"), "s3m_sd_m": float("nan"), "valid_s3m_pixels": int(values.size)}
                    continue
                values = (values * (ds.scales[0] if ds.scales else 1.0)
                          + (ds.offsets[0] if ds.offsets else 0.0)) * factor
                if np.any(values < -0.001) or np.nanpercentile(values, 99) > 15.0:
                    raise ValueError(
                        f"Implausible S3M depths at {name}: min={values.min():.2f}m, p99={np.percentile(values,99):.2f}m. "
                        "Verify --s3m-unit and COG scale/nodata metadata."
                    )
                results[name] = {
                    "s3m_m": float(values.mean()),
                    "s3m_sd_m": float(values.std(ddof=0)),
                    "valid_s3m_pixels": int(values.size),
                }
            return results


def metrics(df: pd.DataFrame, icon_key: str, label: str) -> dict:
    data = df.dropna(subset=[icon_key, "s3m_m"]).copy()
    if data.empty:
        return {"group": label, "n": 0}
    x = data["s3m_m"].to_numpy(dtype=float)
    y = data[icon_key].to_numpy(dtype=float)
    err = y - x
    snow = np.maximum(x, y) >= 0.10
    corr = float(np.corrcoef(x, y)[0, 1]) if len(data) >= 3 and np.std(x) > 0 and np.std(y) > 0 else float("nan")
    return {
        "group": label, "n": len(data), "n_snow": int(snow.sum()),
        "bias_m": float(err.mean()), "mae_m": float(np.mean(np.abs(err))),
        "rmse_m": float(np.sqrt(np.mean(err**2))), "r": corr,
        "snow_bias_m": float(np.mean(err[snow])) if snow.any() else float("nan"),
        "snow_rmse_m": float(np.sqrt(np.mean(err[snow]**2))) if snow.any() else float("nan"),
        "n_dates": int(data["date"].nunique()), "n_sites": int(data["site"].nunique()),
    }


def save_results(frame: pd.DataFrame, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "pairs.csv", index=False)
    good = frame.dropna(subset=["icon_00_m", "s3m_m"]).copy()
    if good.empty:
        raise RuntimeError("No valid ICON+S3M pairs were retrieved.")
    # Avoid evaluating only snow-free valleys: present both overall and snow-cover stats.
    summary = [metrics(frame, "icon_00_m", "All pairs, 00 UTC")]
    summary.append(metrics(frame, "icon_12_m", "All pairs, 12 UTC"))
    for label, group in good.groupby("elevation_class", observed=True):
        summary.append(metrics(group, "icon_00_m", f"Elevation {label}"))
    for site, group in good.groupby("site"):
        summary.append(metrics(group, "icon_00_m", f"Site: {site}"))
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(output / "statistics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    sc = ax.scatter(good["s3m_m"] * 100, good["icon_00_m"] * 100,
                    c=good["icon_alt_m"], s=25, alpha=0.7, cmap="viridis")
    upper = max(100.0, float(np.nanmax(good[["s3m_m", "icon_00_m"]].to_numpy()) * 100 * 1.1))
    ax.plot([0, upper], [0, upper], linestyle="--", color="0.35", lw=1.3, label="1:1")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("S3M-Alps snow depth (cm; ~2 km local average)")
    ax.set_ylabel("ICON-D2 snow depth (cm; 00 UTC)")
    ax.set_title("ICON-D2 vs S3M-Alps | 2024–2025 sample days")
    ax.grid(alpha=0.15)
    fig.colorbar(sc, ax=ax, label="ICON model-grid altitude (m)")
    fig.tight_layout()
    fig.savefig(output / "scatter.png", dpi=170)
    plt.close(fig)

    site_bias = good.assign(bias_cm=(good["icon_00_m"] - good["s3m_m"]) * 100).groupby("site")["bias_cm"].mean()
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(site_bias.sort_values().index, site_bias.sort_values().values, color="tab:blue")
    ax.axvline(0, color="0.25", lw=1)
    ax.set_xlabel("Mean ICON-D2 − S3M-Alps snow depth (cm)")
    ax.set_title("Illustrative sample bias by Alpine location")
    fig.tight_layout()
    fig.savefig(output / "bias_by_site.png", dpi=170)
    plt.close(fig)

    allstats = summary_df.iloc[0]
    caution = """LIMITATIONS: This is a small, non-random model-to-model sample, NOT an independent validation.\n\
S3M is averaged over an approximately 1.6 km square, not an exact conservative 2.2km remap.\n\
S3M daily snapshot timing may not equal ICON's 00 UTC; compare the 12 UTC sensitivity row.\n\
Mountain elevation and grid footprints differ; sites are not independent pixels.\n\
For a publishable spatial anomaly map, repeat with full gridded data, matched topography,\n\
seasonally varying bias and independent snow observations (SLF/MeteoSwiss, GeoSphere, etc.).\n\
Open-Meteo's model archive may contain model-version changes across years.\n"""
    text = (
        "ICON-D2 versus S3M-Alps: first-pass comparison\n"
        f"Sampled {good['date'].nunique()} unique days, {good['site'].nunique()} sites, {len(good)} valid pairs\n"
        f"Mean bias ICON−S3M: {allstats['bias_m']*100:.1f} cm\n"
        f"RMSE: {allstats['rmse_m']*100:.1f} cm; MAE: {allstats['mae_m']*100:.1f} cm; r: {allstats['r']:.3f}\n"
        f"For snow conditions (either model >= 10 cm): bias: {allstats['snow_bias_m']*100:.1f} cm; RMSE {allstats['snow_rmse_m']*100:.1f} cm\n\n"
        + caution
    )
    (output / "REPORT.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Results written to: {output.resolve()}")


def run(args):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    from pystac_client import Client
    from pandas.api.types import CategoricalDtype

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dates = study_dates(args.dense, args.december_window)
    print(f"Comparing {len(dates)} days x {len(LOCATIONS)} locations, model={args.model}.")
    print(f"S3M input units: {args.s3m_unit} (verify against actual raster metadata)")
    catalog = Client.open(STAC_URL)
    session = requests.Session()
    retry = Retry(total=3, connect=3, read=2, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))

    rows = []
    failures = []
    for i, d in enumerate(dates, 1):
        print(f"[{i}/{len(dates)}] {d} downloading ICON and querying S3M ...", flush=True)
        try:
            icon = request_icon_day(session, d, model=args.model)
            item_id, href, meta = find_s3m_cog(catalog, d)
            s3m = sample_s3m(href, icon, args.s3m_unit, meta)
            for name, _, _ in LOCATIONS:
                row = {"date": d.isoformat(), "site": name, "s3m_item": item_id}
                row.update(icon[name])
                row.update(s3m[name])
                rows.append(row)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            failures.append({"date": d.isoformat(), "error": str(e)})
        time.sleep(0.4)

    (out / "run_metadata.json").write_text(json.dumps({
        "dates_requested": [d.isoformat() for d in dates], "locations": LOCATIONS,
        "model": args.model, "s3m_unit": args.s3m_unit,
        "failures": failures, "note": "No S3M reanalysis after 2025-12-31",
    }, indent=2), encoding="utf-8")
    if not rows:
        raise RuntimeError("No dates could be matched. See run_metadata.json for source/API errors.")
    frame = pd.DataFrame(rows)
    frame["elevation_class"] = pd.cut(frame["icon_alt_m"],
        bins=[-100, 1000, 1500, 2000, 2500, 10000],
        labels=["<1000 m", "1000–1500 m", "1500–2000 m", "2000–2500 m", ">2500 m"])
    save_results(frame, out)
    if len(rows) < len(LOCATIONS) * 6:
        print("WARNING: fewer than six complete days. Do not infer a robust bias.", file=sys.stderr)
    if failures:
        print(f"NOTE: {len(failures)} dates failed. Inspect run_metadata.json.", file=sys.stderr)


def self_test():
    # Numerical sanity check, no live downloads / synthetic data only.
    x = pd.DataFrame({
        "date": ["2025-01-15"]*3,
        "site": ["A", "B", "C"],
        "s3m_m": [0.2, 0.4, 0.8],
        "icon_00_m": [0.3, 0.5, 0.9],
    })
    r = metrics(x, "icon_00_m", "test")
    assert abs(r["bias_m"] - 0.1) < 1e-12
    assert abs(r["rmse_m"] - 0.1) < 1e-12
    assert abs(r["r"] - 1) < 1e-12
    assert len(study_dates(False)) == 12
    assert len(study_dates(True)) == 36
    assert len(study_dates(False, True)) == 21
    print("SELF-TEST PASSED (numerical code only; NO REAL DATA downloaded).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--s3m-unit", choices=["auto", "m", "cm", "mm"], default="auto",
                        help="Unit in S3M GeoTIFF (auto requires explicit file metadata).")
    parser.add_argument("--model", default="dwd_icon_d2", help="Open-Meteo model name. Default dwd_icon_d2")
    parser.add_argument("--dense", action="store_true", help="36 sample days rather than 12")
    parser.add_argument("--output", default="comparison_results", help="Output directory")
    parser.add_argument("--december-window", action="store_true", help="Compare 21 December days around 9 December for 2023-2025")
    parser.add_argument("--self-test", action="store_true", help="Test calculations offline, no downloads")
    a = parser.parse_args()
    if a.self_test:
        self_test()
    else:
        run(a)
