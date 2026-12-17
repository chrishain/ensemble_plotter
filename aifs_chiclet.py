#!/usr/bin/env python
"""Chiclet plot of ECMWF AIFS ENS forecasts at a point, from dynamical.org.

For a user-defined latitude/longitude and one or more variables, this reads
the most recent complete AIFS ENS run (51 members, 6-hourly to 360 h) from the
dynamical.org Icechunk archive and draws, per variable, a grid of coloured
cells: one row per ensemble member (control first) plus an ensemble-mean row
at the bottom, one column per forecast step.

Only one Zarr chunk per variable is read (~12 MiB), so it runs in seconds.

Requires: dynamical-catalog>=1 (brings icechunk, xarray, zarr), matplotlib.

Examples
--------
    python aifs_chiclet.py --lat 35.0 --lon -97.5 --var temperature_2m
    python aifs_chiclet.py --lat 33.75 --lon -84.4 \
        --var temperature_2m precipitation_surface wind_speed_10m --hours 240
    python aifs_chiclet.py --lat 40.0 --lon -105.0 --var temperature_2m \
        --imperial --cmap coolwarm --vmin 0 --vmax 60
    python aifs_chiclet.py --lat 40.0 --lon -105.0 \
        --var temperature_2m precipitation_surface --cmap turbo Blues --vmin -10 auto --vmax 30 auto
    python aifs_chiclet.py --list-vars

Data: ECMWF AIFS ENS forecast data processed by dynamical.org from ECMWF Open
Data (CC BY 4.0 and ECMWF Terms of Use).
"""
from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

DATASET_ID = "ecmwf-aifs-ens-forecast"
ATTRIBUTION = "ECMWF AIFS ENS forecast data processed by dynamical.org from ECMWF Open Data (CC BY 4.0)"
STEP_SECONDS = 6 * 3600  # dataset is 6-hourly


@dataclass
class VarSpec:
    """How to convert and colour one variable."""

    label: str
    units: str
    cmap: str
    scale: float = 1.0
    offset: float = 0.0
    sequential_from_zero: bool = False  # e.g. precip: white at 0
    sources: tuple[str, ...] = ()  # for derived variables
    levels: tuple[float, ...] = ()  # fixed colour levels; values below the first are white
    vmin: float | None = None  # user colour range; None = automatic
    vmax: float | None = None


# Display settings per variable. Anything in the archive not listed here is
# still plotted, with its native units and a generic colour map.
VARS: dict[str, VarSpec] = {
    "temperature_2m": VarSpec("2 m temperature", "°C", "RdYlBu_r"),
    "dew_point_temperature_2m": VarSpec("2 m dew point", "°C", "BrBG"),
    "temperature_850hpa": VarSpec("850 hPa temperature", "°C", "RdYlBu_r"),
    "temperature_925hpa": VarSpec("925 hPa temperature", "°C", "RdYlBu_r"),
    "precipitation_surface": VarSpec(
        "6 h precipitation", "mm / 6 h", "YlGnBu", scale=STEP_SECONDS, sequential_from_zero=True,
        levels=(0.1, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50),
    ),
    "pressure_reduced_to_mean_sea_level": VarSpec("MSL pressure", "hPa", "viridis", scale=0.01),
    "pressure_surface": VarSpec("Surface pressure", "hPa", "viridis", scale=0.01),
    "geopotential_height_500hpa": VarSpec("500 hPa height", "dam", "Spectral_r", scale=0.1),
    "geopotential_height_850hpa": VarSpec("850 hPa height", "m", "Spectral_r"),
    "geopotential_height_925hpa": VarSpec("925 hPa height", "m", "Spectral_r"),
    "total_cloud_cover_atmosphere": VarSpec("Total cloud cover", "%", "Greys_r"),
    "downward_short_wave_radiation_flux_surface": VarSpec(
        "Downward shortwave (6 h mean)", "W m⁻²", "inferno", sequential_from_zero=True
    ),
    "downward_long_wave_radiation_flux_surface": VarSpec(
        "Downward longwave (6 h mean)", "W m⁻²", "magma"
    ),
    "wind_u_10m": VarSpec("10 m U wind", "m s⁻¹", "PuOr"),
    "wind_v_10m": VarSpec("10 m V wind", "m s⁻¹", "PuOr"),
    "wind_u_100m": VarSpec("100 m U wind", "m s⁻¹", "PuOr"),
    "wind_v_100m": VarSpec("100 m V wind", "m s⁻¹", "PuOr"),
    # Derived from the U and V components.
    "wind_speed_10m": VarSpec(
        "10 m wind speed", "m s⁻¹", "YlOrRd", sequential_from_zero=True,
        sources=("wind_u_10m", "wind_v_10m"),
    ),
    "wind_speed_100m": VarSpec(
        "100 m wind speed", "m s⁻¹", "YlOrRd", sequential_from_zero=True,
        sources=("wind_u_100m", "wind_v_100m"),
    ),
}
# Imperial conversions, keyed on the metric display unit: (unit, scale, offset).
# Pressure (hPa = mb), heights, cloud cover and radiation keep their units.
IMPERIAL = {
    "°C": ("°F", 1.8, 32.0),
    "mm / 6 h": ("in / 6 h", 1 / 25.4, 0.0),
    "m s⁻¹": ("mph", 2.236936, 0.0),
}
IMPERIAL_LEVELS = {
    "precipitation_surface": (0.01, 0.02, 0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 1, 1.5, 2, 3),
}
DIVERGING = {"wind_u_10m", "wind_v_10m", "wind_u_100m", "wind_v_100m"}


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
def open_dataset() -> xr.Dataset:
    """Open the archive lazily; storage is resolved from dynamical.org's STAC."""
    import dynamical_catalog

    return dynamical_catalog.open(DATASET_ID, chunks=None)


def wrap_lon(lon: float) -> float:
    """Accept 0..360 or -180..180 and return -180..180 (the archive's convention)."""
    return ((lon + 180.0) % 360.0) - 180.0


def raw_sources(names: list[str]) -> list[str]:
    out: list[str] = []
    for n in names:
        spec = VARS.get(n)
        for s in (spec.sources if spec and spec.sources else (n,)):
            if s not in out:
                out.append(s)
    return out


def read_point(ds: xr.Dataset, sources: list[str], init_time, lat: float, lon: float) -> xr.Dataset:
    """Load (lead_time, ensemble_member) series at the nearest grid point."""
    sub = ds[sources].sel(init_time=init_time).sel(latitude=lat, longitude=lon, method="nearest")
    return sub.load()


def is_complete(point: xr.Dataset, max_lead: pd.Timedelta, min_fraction: float) -> bool:
    """True if every source variable is (almost) fully populated up to max_lead.

    Lead 0 is skipped: period-average variables (precipitation, radiation) are
    undefined at the initial step.
    """
    leads = point.lead_time.values
    keep = (leads > np.timedelta64(0, "s")) & (leads <= max_lead.to_timedelta64())
    for name in point.data_vars:
        vals = point[name].values[keep]
        if vals.size == 0 or np.isfinite(vals).mean() < min_fraction:
            return False
    return True


def find_latest_run(
    ds: xr.Dataset, sources: list[str], lat: float, lon: float, max_lead: pd.Timedelta,
    allow_partial: bool, lookback: int = 8,
) -> tuple[pd.Timestamp, xr.Dataset]:
    """Walk back from the newest init_time until a run is populated at this point.

    The newest run may still be arriving, so its later lead times can be NaN.
    """
    inits = ds.init_time.values
    min_fraction = 0.0 if allow_partial else 0.98
    for k in range(1, min(lookback, len(inits)) + 1):
        it = inits[-k]
        point = read_point(ds, sources, it, lat, lon)
        if allow_partial and any(np.isfinite(point[v].values).any() for v in point.data_vars):
            return pd.Timestamp(it), point
        if is_complete(point, max_lead, min_fraction):
            if k > 1:
                print(f"note: {pd.Timestamp(inits[-1]):%Y-%m-%d %HZ} run is incomplete; "
                      f"using {pd.Timestamp(it):%Y-%m-%d %HZ}")
            return pd.Timestamp(it), point
    raise RuntimeError(f"No complete run found in the last {lookback} init times "
                       "(try --allow-partial or --init).")


def display_spec(
    name: str, native_units: str = "", imperial: bool = False, cmap: str | None = None,
    vmin: float | None = None, vmax: float | None = None,
) -> VarSpec:
    """The VarSpec to plot with: built-in settings plus the user's unit, colour and range choices."""
    spec = VARS.get(name) or VarSpec(name.replace("_", " "), native_units, "viridis")
    if imperial and spec.units in IMPERIAL:
        units, a, b = IMPERIAL[spec.units]
        spec = replace(spec, units=units, scale=spec.scale * a, offset=spec.offset * a + b,
                       levels=IMPERIAL_LEVELS.get(name, ()))
    if cmap:
        spec = replace(spec, cmap=cmap)
    if vmin is not None or vmax is not None:
        spec = replace(spec, vmin=vmin, vmax=vmax, levels=())  # a user range replaces fixed levels
    return spec


def derive(point: xr.Dataset, name: str, spec: VarSpec | None = None) -> xr.DataArray:
    """Return the requested variable (raw or derived) in display units, dims (member, lead)."""
    spec = spec or display_spec(name)
    if spec.sources:
        u, v = (point[s] for s in spec.sources)
        da = np.hypot(u, v)
    else:
        da = point[name]
    da = da * spec.scale + spec.offset
    return da.transpose("ensemble_member", "lead_time")


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def make_norm(name: str, data: np.ndarray, spec: VarSpec, cmap_name: str, nlev: int = 12):
    """Discrete colour levels so equal colours mean equal bins across the chart."""
    if spec.levels:
        levels = np.asarray(spec.levels, dtype=float)
        colors = plt.get_cmap(cmap_name)(np.linspace(0.08, 1, len(levels)))
        cmap = ListedColormap(colors[:-1])
        cmap.set_under("white")
        cmap.set_over(colors[-1])
        cmap.set_bad("#d9d9d9")
        return cmap, BoundaryNorm(levels, cmap.N)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        finite = np.array([0.0, 1.0])
    lo, hi = np.percentile(finite, [1, 99])
    if spec.sequential_from_zero:
        lo = 0.0
        hi = max(hi, finite.max() * 0.5, 1e-6)
    elif name in DIVERGING:
        m = max(abs(lo), abs(hi), 1e-6)
        lo, hi = -m, m
    user_range = spec.vmin is not None and spec.vmax is not None
    lo = spec.vmin if spec.vmin is not None else lo
    hi = spec.vmax if spec.vmax is not None else hi
    if hi <= lo:
        hi = lo + 1.0
    if user_range:  # exact user bounds, evenly split
        levels = np.linspace(lo, hi, nlev + 1)
    else:
        levels = matplotlib.ticker.MaxNLocator(nbins=nlev).tick_values(lo, hi)
        if spec.vmin is not None:
            levels = levels[levels >= lo] if levels[0] < lo else levels
            levels = np.unique(np.concatenate([[lo], levels]))
        if spec.vmax is not None:
            levels = np.unique(np.concatenate([levels[levels <= hi], [hi]]))
    base = plt.get_cmap(cmap_name)
    colors = base(np.linspace(0, 1, len(levels) + 1))
    if spec.sequential_from_zero and levels[0] <= 0:
        colors[:2] = (1, 1, 1, 1)  # lowest bin (≈0, e.g. no rain) shown white
    cmap = ListedColormap(colors[1:-1])
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    cmap.set_bad("#d9d9d9")
    norm = BoundaryNorm(levels, cmap.N)
    return cmap, norm


def auto_decimals(data: np.ndarray) -> int:
    """Decimal places for cell labels, from the typical size of the values."""
    finite = np.abs(data[np.isfinite(data)])
    if finite.size == 0:
        return 0
    big = np.nanpercentile(finite, 95)
    return 0 if big >= 20 else (1 if big >= 1 else 2)


def annotate_cells(ax, x: np.ndarray, yc: np.ndarray, values: np.ndarray, cmap, norm,
                   decimals: int, fontsize: float, blank_zero: bool):
    """Write each cell's value at its centre, black or white to suit the fill colour."""
    for i, y in enumerate(yc):
        for j, xv in enumerate(x):
            v = values[i, j]
            if not np.isfinite(v):
                continue
            txt = f"{v:.{decimals}f}"
            if float(txt) == 0:
                if blank_zero:
                    continue
                txt = txt.lstrip("-")  # no "-0.0"
            r, g, b, _ = cmap(norm(v))
            colour = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"
            ax.text(xv, y, txt, ha="center", va="center", fontsize=fontsize, color=colour,
                    clip_on=True)


def plot_panel(ax, cax, da: xr.DataArray, name: str, spec: VarSpec, valid_times: pd.DatetimeIndex,
               mean_gap: float, nlev: int = 12, values: str | None = None,
               decimals: int | None = None):
    members = da.values  # (51, nlead)
    with warnings.catch_warnings():  # all-NaN columns (e.g. precip at lead 0) stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(members, axis=0, keepdims=True)
    cmap, norm = make_norm(name, members, spec, spec.cmap, nlev)

    # Column edges in date space, centred on each valid time.
    x = mdates.date2num(valid_times.to_pydatetime())
    dx = np.diff(x).mean() if len(x) > 1 else 0.25
    xe = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])

    n = members.shape[0]
    # Members on rows 0..n-1 from the top; mean below a small gap.
    ye_members = np.arange(n + 1)
    ye_mean = np.array([n + mean_gap, n + mean_gap + 2.0])  # mean row 2x taller

    kw = dict(cmap=cmap, norm=norm, edgecolors="white", linewidth=0.3, shading="flat")
    im = ax.pcolormesh(xe, ye_members, np.ma.masked_invalid(members), **kw)
    ax.pcolormesh(xe, ye_mean, np.ma.masked_invalid(mean), **{**kw, "linewidth": 0.6})

    if values:
        dec = auto_decimals(members) if decimals is None else decimals
        blank = spec.sequential_from_zero
        if values == "all":
            annotate_cells(ax, x, np.arange(n) + 0.5, members, cmap, norm, dec, 5, blank)
        annotate_cells(ax, x, [ye_mean.mean()], mean, cmap, norm, dec,
                       6 if values == "all" else 7, blank)

    ax.set_ylim(ye_mean[-1], 0)
    ticks = [0.5] + [i + 0.5 for i in range(5, n, 5)] + [ye_mean.mean()]
    labels = ["ctl"] + [str(i) for i in range(5, n, 5)] + ["mean"]
    ax.set_yticks(ticks, labels)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.set_ylabel("ensemble member")
    ax.set_title(f"{spec.label} [{spec.units}]", loc="left", fontsize=11, fontweight="bold")

    # Day separators at 00 UTC.
    for d in pd.date_range(valid_times[0].ceil("D"), valid_times[-1], freq="D"):
        ax.axvline(mdates.date2num(d.to_pydatetime()), color="0.5", lw=0.5, alpha=0.35, zorder=1.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    cb = plt.colorbar(im, cax=cax, extend="both")
    cb.set_label(spec.units)
    cb.ax.tick_params(labelsize=8)


def make_figure(point: xr.Dataset, names: list[str], init: pd.Timestamp, req_lat: float,
                req_lon: float, max_lead: pd.Timedelta, out: Path, location: str | None,
                specs: dict[str, VarSpec] | None = None, nlev: int = 12,
                values: str | None = None, decimals: int | None = None):
    point = point.sel(lead_time=slice(None, max_lead.to_timedelta64()))
    valid = pd.DatetimeIndex(init + pd.to_timedelta(point.lead_time.values))

    ncol = len(valid)
    width = min(max(8.0, 0.22 * ncol + 3), 22)
    fig_h_panel = 6.0
    if values == "all":  # room for a number in every cell
        width = 0.36 * ncol + 3
        fig_h_panel = 0.16 * (point.sizes["ensemble_member"] + 3)
    fig, axes = plt.subplots(
        len(names), 2, figsize=(width, fig_h_panel * len(names) + 0.8),
        gridspec_kw=dict(width_ratios=[1, 0.015]), squeeze=False, layout="constrained",
    )
    specs = specs or {}
    for (ax, cax), name in zip(axes, names):
        spec = specs.get(name) or display_spec(name, point[name].attrs.get("units", "") if name in point else "")
        plot_panel(ax, cax, derive(point, name, spec), name, spec, valid, mean_gap=0.8, nlev=nlev,
                   values=values, decimals=decimals)

    locator = mdates.DayLocator()
    for ax, _ in axes:
        ax.set_xlim(mdates.date2num(valid[0]) - 0.125, mdates.date2num(valid[-1]) + 0.125)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d %b"))
        ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
        ax.tick_params(axis="x", labelsize=8)
    axes[-1][0].set_xlabel("valid time (UTC)")

    g_lat, g_lon = float(point.latitude), float(point.longitude)
    where = f"{location} · " if location else ""
    fig.suptitle(
        f"ECMWF AIFS ENS · init {init:%Y-%m-%d %H} UTC · {where}"
        f"{g_lat:.2f}°, {g_lon:.2f}° (requested {req_lat:.3f}°, {req_lon:.3f}°)",
        x=0.01, ha="left", fontsize=12,
    )
    fig.supxlabel(ATTRIBUTION, x=0.99, ha="right", fontsize=7, color="0.4")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lat", type=float, help="latitude, degrees north")
    p.add_argument("--lon", type=float, help="longitude, degrees east (-180..180 or 0..360)")
    p.add_argument("--site", help="ASOS/ICAO station ID instead of --lat/--lon, e.g. KHSV "
                                  "(looked up in us_stations.csv; 'HSV' also works)")
    p.add_argument("--stations", type=Path, help="station CSV for --site "
                                                 "(default: us_stations.csv next to this script)")
    p.add_argument("--var", nargs="+", default=["temperature_2m"],
                   help="one or more variables (one panel each); see --list-vars")
    p.add_argument("--hours", type=int, default=360, help="max lead time to plot (h), default 360")
    p.add_argument("--init", help="init time to use instead of the latest, e.g. 2026-12-15T12")
    p.add_argument("--allow-partial", action="store_true",
                   help="use the newest run even if it is still arriving (missing cells grey)")
    p.add_argument("--name", help="optional place name for the title")
    p.add_argument("--out", type=Path, help="output PNG (default: aifs_chiclet_<vars>_<site or lat_lon>_<init>.png)")
    p.add_argument("--csv", action="store_true", help="also write the plotted values to CSV")
    p.add_argument("--imperial", action="store_true",
                   help="°F, inches, mph (pressure stays hPa/mb; heights stay m/dam)")
    p.add_argument("--cmap", nargs="+", metavar="NAME",
                   help="matplotlib colormap(s), e.g. turbo or RdBu_r: one for all panels or one per --var")
    p.add_argument("--vmin", nargs="+", metavar="V",
                   help="colour-scale minimum(s) in display units: one for all or one per --var; 'auto' to skip")
    p.add_argument("--vmax", nargs="+", metavar="V", help="colour-scale maximum(s); as --vmin")
    p.add_argument("--nlevels", type=int, default=12, help="number of colour bins (default 12)")
    p.add_argument("--values", nargs="?", const="all", choices=("all", "mean"),
                   help="print the numeric value in each chiclet: 'all' (default when given "
                        "bare; enlarges the figure) or 'mean' (ensemble-mean row only)")
    p.add_argument("--decimals", type=int, help="decimal places for --values (default: automatic)")
    p.add_argument("--list-vars", action="store_true", help="list variables and exit")
    a = p.parse_args(argv)

    if a.list_vars:
        ds = open_dataset()
        print("archive variables:")
        for v in sorted(ds.data_vars):
            print(f"  {v:45s} {ds[v].attrs.get('units', '')}")
        print("derived:")
        for v, s in VARS.items():
            if s.sources:
                print(f"  {v:45s} from {', '.join(s.sources)}")
        return
    site_tag = None
    if a.site:
        if a.lat is not None or a.lon is not None:
            p.error("give either --site or --lat/--lon, not both")
        import stations

        try:
            st = stations.lookup(a.site, a.stations or stations.DEFAULT_CSV)
        except LookupError as e:
            p.error(str(e))
        a.lat, a.lon = st.lat, st.lon
        a.name = a.name or st.label
        site_tag = st.icao
        print(f"{st.label}: {st.lat:.3f}, {st.lon:.3f}")
    if a.lat is None or a.lon is None:
        p.error("--lat and --lon are required")
    if not -90 <= a.lat <= 90:
        p.error("--lat must be within -90..90")
    if not 0 <= a.hours <= 360:
        p.error("--hours must be within 0..360")
    if a.nlevels < 2:
        p.error("--nlevels must be at least 2")

    def per_var(values, flag, conv):
        if not values:
            return [None] * len(a.var)
        if len(values) not in (1, len(a.var)):
            p.error(f"{flag} takes 1 value or one per --var ({len(a.var)}), got {len(values)}")
        try:
            vals = [conv(v) for v in values]
        except ValueError as e:
            p.error(f"{flag}: {e}")
        return vals * len(a.var) if len(vals) == 1 else vals

    def num(v):
        return None if v.lower() == "auto" else float(v)

    def cmap_name(v):
        if v not in matplotlib.colormaps:
            raise ValueError(f"unknown colormap {v!r} (see matplotlib's colormap list)")
        return v

    cmaps = per_var(a.cmap, "--cmap", cmap_name)
    vmins = per_var(a.vmin, "--vmin", num)
    vmaxs = per_var(a.vmax, "--vmax", num)
    for name, lo, hi in zip(a.var, vmins, vmaxs):
        if lo is not None and hi is not None and hi <= lo:
            p.error(f"{name}: --vmax ({hi}) must be greater than --vmin ({lo})")

    lon = wrap_lon(a.lon)
    ds = open_dataset()
    sources = raw_sources(a.var)
    unknown = [s for s in sources if s not in ds.data_vars]
    if unknown:
        p.error(f"unknown variable(s): {', '.join(unknown)} (see --list-vars)")
    max_lead = pd.Timedelta(hours=a.hours)

    if a.init:
        init = pd.Timestamp(a.init)
        point = read_point(ds, sources, init, a.lat, lon)
    else:
        init, point = find_latest_run(ds, sources, a.lat, lon, max_lead, a.allow_partial)

    where = site_tag or f"{a.lat:.2f}_{lon:.2f}"
    out = a.out or Path(f"aifs_chiclet_{'-'.join(a.var)}_{where}_{init:%Y%m%d%H}.png")
    specs = {
        name: display_spec(name, point[name].attrs.get("units", "") if name in point else "",
                           a.imperial, cm, lo, hi)
        for name, cm, lo, hi in zip(a.var, cmaps, vmins, vmaxs)
    }
    make_figure(point, a.var, init, a.lat, lon, max_lead, out, a.name, specs, a.nlevels,
                a.values, a.decimals)
    print(f"wrote {out}")

    if a.csv:
        pt = point.sel(lead_time=slice(None, max_lead.to_timedelta64()))
        frames = []
        for name in a.var:
            da = derive(pt, name, specs[name])
            df = da.to_pandas().T  # rows lead_time, cols member
            df.columns = [f"m{int(c):02d}" for c in df.columns]
            df["mean"] = df.mean(axis=1)
            df.insert(0, "valid_time", init + df.index)
            df.insert(0, "units", specs[name].units)
            df.insert(0, "variable", name)
            frames.append(df)
        csv = out.with_suffix(".csv")
        pd.concat(frames).to_csv(csv, index_label="lead_time")
        print(f"wrote {csv}")


if __name__ == "__main__":
    main()
