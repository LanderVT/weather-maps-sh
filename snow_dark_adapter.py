"""Display-only adapter for the Sneeuwhoogte dark/slate map layout.

The reference module contains the user's graphical design.  This adapter is
installed *after* loading each existing science script and replaces only its
plot functions.  No model downloads, numerical fields, window definitions,
densities, snowpack equations, or forecast data are altered.
"""

from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, LinearSegmentedColormap

import map_style_reference as style
from weather_regions import REGION_EXTENTS
from weather_cache import map_path, render_key, reuse_render, save_render

# Exact dezelfde neutrale tint voor sneeuwgrens en vorstgrens.
ICON_D2_MASK_GRAY = "#c8cdd3"


def icon_d2_grey_mask(kind, field, hsurf):
    """Display-only mask: DWD undefined snow limit or terrain above a limit.

    SNOWLMT can be missing/NaN over cold high-altitude terrain. On the dark
    basemap those cells previously appeared almost black, even when the
    freezing-level map displayed the same area in light gray. These pixels
    now get the same solid light-gray fill. No model data are changed.
    """
    field = np.ma.filled(np.ma.asarray(field, dtype=float), np.nan)
    if hsurf is None:
        return np.zeros(field.shape, dtype=bool)
    hsurf = np.ma.filled(np.ma.asarray(hsurf, dtype=float), np.nan)
    if hsurf.shape != field.shape:
        raise ValueError("ICON-D2 terrain grid differs from snow/freezing limit")
    terrain_valid = np.isfinite(hsurf)
    if kind == "hzerocl":
        return terrain_valid & np.isfinite(field) & (field <= hsurf + 10.0)
    if kind == "snowlmt":
        # Also cover undefined SNOWLMT cells: previously the almost-black
        # background was visible here, especially along high mountain ridges.
        return terrain_valid & (~np.isfinite(field) | (hsurf >= field))
    return np.zeros(field.shape, dtype=bool)


def configure(mod, *, theme: str | None = None) -> None:
    """Copy the model's existing palettes and output settings to the renderer."""
    choice = theme or os.environ.get("SNOW_MAP_THEME", "slate").strip().lower()
    if choice not in style.THEMES:
        raise ValueError("SNOW_MAP_THEME must be graphite, slate, night, or ice")
    style.apply_theme(choice)
    model_prefix = getattr(mod, "FILE_PREFIX", "icon_d2")
    style.REGION_TITLE_OVERRIDES = ({"full": "West-Europa"} if model_prefix == "icon_d2" else {})
    style.BENELUX_LABEL_CAP = 18 if model_prefix in ("ecmwf", "gfs", "icon_eu") else 8
    style.USE_ESRI_RELIEF = bool(mod.USE_ESRI_RELIEF)
    style.ESRI_ZOOM = mod.ESRI_ZOOM
    style.DPI = mod.DPI
    style.LOGO_PATH = mod.LOGO_PATH
    style.TILE_CACHE_DIR = mod.TILE_CACHE_DIR
    style.OUTPUT_DIR = mod.OUTPUT_DIR
    style.LOCAL_TZ = mod.LOCAL_TZ
    style._DARK_LOGO = None
    style.SNOW_LEVELS = np.asarray(mod.SNOW_LEVELS)
    style.SNOW_COLORS = list(mod.SNOW_COLORS)
    style.SNOW_MIN_CM = float(mod.SNOW_MIN_CM)
    style.CITIES = list(mod.CITIES)
    style.PRIORITY_CITIES = dict(mod.PRIORITY_CITIES)
    style.MAX_CITY_LABELS = dict(mod.MAX_CITY_LABELS)
    style.MIN_CITY_DISTANCE_PX = dict(mod.MIN_CITY_DISTANCE_PX)
    # Extra map areas inherit the Alpine label collision rules.
    for area in ('alps_west', 'alps_east'):
        style.PRIORITY_CITIES[area] = list(style.PRIORITY_CITIES.get('alps', []))
        style.MAX_CITY_LABELS[area] = 36
        style.MIN_CITY_DISTANCE_PX[area] = style.MIN_CITY_DISTANCE_PX.get('alps', 16)
        style.CITY_FONT[area] = 8.0
        style.CITY_FONT_DARK[area] = 10.5
        style.GRID_COLS[area] = 5
        style.GRID_ROWS[area] = 4
        style.GRID_CELL_CAP[area] = 4
    print(f"KAARTSTIJL: dark/{choice}; {style.DPI} DPI; berekeningen ongewijzigd", flush=True)


def terrain_for_display(x, y, terrain) -> None:
    """Give the background renderer a terrain field already used by the model."""
    style.set_dark_terrain(x, y, terrain)


def _rgba_snow(data, x, y, terrain=None):
    """Apply the reference script's palette/shading to existing snow values."""
    data = np.asarray(data, dtype=float)
    z = np.ma.masked_where(~np.isfinite(data) | (data < style.SNOW_MIN_CM), data)
    return style.shade_snow_rgba(x, y, z, x, y, terrain)


def _plot_rgba(ax, proj, rgba, x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("Snow-map grid must contain at least two x/y coordinates")
    hx = (x[1] - x[0]) / 2
    hy = (y[1] - y[0]) / 2
    ax.imshow(
        rgba, origin="lower",
        extent=(x[0] - hx, x[-1] + hx, y[0] - hy, y[-1] + hy),
        transform=proj, interpolation="bilinear",
        interpolation_stage="rgba", zorder=3,
    )





def render_snowdays(lib, data, x, y, extent, area, run, start, end,
                    rain=None, total=False, *, terrain=None):
    """Replacement for *plot_snowfall* only, matching original filenames."""
    start_dt = (run + timedelta(hours=start)).astimezone(lib.LOCAL_TZ)
    end_dt = (run + timedelta(hours=end)).astimezone(lib.LOCAL_TZ)

    if rain is None:
        product = "Nieuwe sneeuw op de grond"
        subtitle = "Alleen nieuw gevallen sneeuw, na inklinken en smelten (cm)"
        outfile = lib.OUTPUT_DIR / (
            f"{lib.FILE_PREFIX}_sneeuw_op_grond_{area}_{run:%Y%m%d_%H}z_"
            f"f{start:03d}-{end:03d}.png"
        )
        date_text = style.fmt_pill(end_dt)
    else:
        product = "Cumulatieve sneeuwval" if total else "Sneeuwval"
        subtitle = "Verwachte sneeuwval (cm), niet de bestaande sneeuwhoogte"
        outfile = lib.OUTPUT_DIR / (
            f"{lib.FILE_PREFIX}_sneeuwval{'_regen' if lib.SHOW_RAIN else ''}"
            f"{'_cumulatief' if total else ''}_{area}_"
            f"{run:%Y%m%d_%H}z_f{start:03d}-{end:03d}.png"
        )
        date_text = f"{style.fmt_pill(start_dt)}  →  {style.fmt_pill(end_dt)}"

    outfile = map_path(outfile)
    key = render_key(outfile, data, x, y, terrain, settings=(extent, style.DPI, start, end))
    if reuse_render(outfile,key): return
    fig, ax, proj = style.dark_axes(extent)
    rgba = _rgba_snow(data, x, y, terrain)
    _plot_rgba(ax, proj, rgba, x, y)
    cmap, norm = style.snow_dark_cmap()
    fig_title = f"{product} – {style.region_title(area)}"
    style.finish_map_dark(
        fig, ax, fig_title, subtitle, date_text,
        f"{product} (cm)", cmap, norm,
        list(style.SNOW_LEVELS),
        [str(t) for t in style.SNOW_LEVELS[:-1]] + [f"{style.SNOW_LEVELS[-1]}+"],
        outfile, extent, area, run,
    )
    save_render(outfile,key)


def install_snowdays(mod, *, render_areas=None, extra_dpi=None):
    """Only replace map generation; all other module functions are untouched."""
    configure(mod)
    terrain_state = {"x": None, "y": None, "dem": None}

    def set_terrain(x, y, dem):
        terrain_state.update(x=x, y=y, dem=dem)
        terrain_for_display(x, y, dem)

    def plot(data, x, y, extent, area, run, start, end, rain=None, total=False):
        dem = terrain_state['dem']
        if dem is not None and np.shape(dem) != np.shape(data):
            dem = None
        def draw(field, xx, yy, bounds, region, rainfall, relief):
            old_dpi = style.DPI if extra_dpi is not None else None
            try:
                if extra_dpi is not None and region != 'alps':
                    style.DPI = extra_dpi
                render_snowdays(mod, field, xx, yy, bounds, region, run, start, end,
                                rainfall, total, terrain=relief)
            finally:
                if old_dpi is not None:
                    style.DPI = old_dpi
        if render_areas is None or area in render_areas:
            draw(data, x, y, extent, area, rain, dem)
        if area != 'alps' or render_areas is None:
            return
        for zoom in ('alps_west', 'alps_east'):
            if zoom not in render_areas:
                continue
            w,e,s,n = REGION_EXTENTS[zoom]
            ix = np.flatnonzero((x >= w-0.02) & (x <= e+0.02))
            iy = np.flatnonzero((y >= s-0.02) & (y <= n+0.02))
            if ix.size < 2 or iy.size < 2:
                raise ValueError(f'No grid coverage for {zoom}')
            sel = np.ix_(iy,ix)
            zoom_dem = dem[sel] if dem is not None else None
            # Draw the cropped source field, not a scaled PNG. The shared
            # full-Alps DEM remains available to the backdrop renderer.
            rain_crop = rain[sel] if isinstance(rain, np.ndarray) and rain.shape == data.shape else rain
            draw(data[sel], x[ix], y[iy], REGION_EXTENTS[zoom], zoom, rain_crop, zoom_dem)

    mod.plot_snowfall = plot
    return set_terrain


def install_icon_d2(mod):
    """Change only plot_altitude/plot_snowfall of the existing ICON-D2 code."""
    configure(mod)
    terrain_state = {"terrain": None, "x": None, "y": None}

    def altitude(field, x, y, extent, area, run, step, kind, hsurf=None):
        if hsurf is not None:
            terrain_state.update(terrain=hsurf, x=x, y=y)
            terrain_for_display(x, y, hsurf)
        noun = "Vorstgrens" if kind == "hzerocl" else "Sneeuwgrens"
        stem = "icon_d2_vorstgrens" if kind == "hzerocl" else "icon_d2_sneeuwgrens"
        outfile = mod.OUTPUT_DIR / (
            f"{stem}_{area}_{run:%Y%m%d_%H}z_f{step:03d}_"
            f"{(run + timedelta(hours=step)):%Y%m%d_%H}z.png"
        )
        outfile = map_path(outfile)
        key = render_key(outfile,field,x,y,hsurf,settings=(extent,style.DPI,kind))
        if reuse_render(outfile,key): return
        fig, ax, proj = style.dark_axes(extent)
        cmap = LinearSegmentedColormap.from_list(
            kind, mod.ALT_COLORS, N=len(mod.ALT_LEVELS)-1,
        )
        cmap.set_bad((0, 0, 0, 0))
        cmap.set_over(mod.ALT_COLORS[-1])
        norm = BoundaryNorm(mod.ALT_LEVELS, cmap.N)
        field = np.ma.filled(np.ma.asarray(field, dtype=float), np.nan)
        mask = icon_d2_grey_mask(kind, field, hsurf)
        z = np.ma.masked_where(mask | ~np.isfinite(field), field)
        ax.contourf(
            x, y, z, levels=mod.ALT_LEVELS, cmap=cmap, norm=norm,
            transform=proj, extend="max", zorder=3,
            alpha=style.ALT_ALPHA_DARK, antialiased=True,
        )
        if mask.any():
            ax.contourf(
                x, y, mask.astype(float), levels=[0.5, 1.5],
                colors=[ICON_D2_MASK_GRAY], transform=proj, zorder=6,
                antialiased=False,
            )
            print(f"{kind}: {int(mask.sum())} grey terrain cells", flush=True)
        valid_time = (run + timedelta(hours=step)).astimezone(mod.LOCAL_TZ)
        ticks = list(range(0, int(mod.ALT_LEVELS[-1])+1, 500))
        style.finish_map_dark(
            fig, ax, f"{noun} – {style.region_title(area)}", "",
            style.fmt_long(valid_time), f"{noun} (m)",
            cmap, norm, ticks,
            [str(t) for t in ticks[:-1]] + [f"{ticks[-1]}+"],
            outfile, extent, area, run,
        )
        save_render(outfile,key)

    def snowfall(data, x, y, extent, area, run, name, start, end):
        terr = terrain_state["terrain"]
        if terr is not None and np.shape(terr) != np.shape(data):
            terr = None
        outfile = map_path(mod.OUTPUT_DIR / (
            f"icon_d2_verse_sneeuw_{area}_{run:%Y%m%d_%H}z_{name}.png"
        ))
        key = render_key(outfile,data,x,y,terr,settings=(extent,style.DPI,start,end))
        if reuse_render(outfile,key): return
        # Preserve original map interpolation and DWD precipitation.
        xf, yf, zf = mod.interpolate_snow(x,y,data,extent,area)
        fig, ax, proj = style.dark_axes(extent)
        rgba = style.shade_snow_rgba(xf,yf,zf,x,y,terr)
        _plot_rgba(ax,proj,rgba,xf,yf)
        start_dt = (run + timedelta(hours=start)).astimezone(mod.LOCAL_TZ)
        end_dt = (run + timedelta(hours=end)).astimezone(mod.LOCAL_TZ)
        product = "Cumulatieve sneeuwval" if name == "cumulatief" else "Sneeuwval"
        cmap, norm = style.snow_dark_cmap()
        style.finish_map_dark(
            fig, ax, f"{product} – {style.region_title(area)}",
            "Verwachte sneeuwval (cm), niet de bestaande sneeuwhoogte",
            f"{style.fmt_pill(start_dt)}  →  {style.fmt_pill(end_dt)}",
            f"{product} (cm)", cmap, norm, list(style.SNOW_LEVELS),
            [str(t) for t in style.SNOW_LEVELS[:-1]] + [f"{style.SNOW_LEVELS[-1]}+"],
            outfile, extent, area, run,
        )
        save_render(outfile,key)

    mod.plot_altitude = altitude
    mod.plot_snowfall = snowfall
