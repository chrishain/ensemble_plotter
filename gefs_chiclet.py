#!/usr/bin/env python
"""Chiclet plot of NOAA GEFS 0.25° forecasts at a point, from dynamical.org.

For a user-defined latitude/longitude and one or more variables, this reads
the most recent complete GEFS run (31 members: control + 30 perturbed,
3-hourly to 240 h) from dynamical.org's "NOAA GEFS forecast, 10 day,
0.25 degree, virtual" archive and draws, per variable, a grid of coloured
cells: one row per ensemble member (control first) plus an ensemble-mean row
at the bottom, one column per forecast step.

Data volume: this archive is map-optimized. Each stored chunk is one whole
global field for one member and step, so a point series needs every
(member, step) field: about 2,500 GRIB messages per variable at 3-hourly
steps. They are fetched concurrently (--workers), but expect a few minutes
and roughly 1-2 GB of download per variable. Use --step 6 to halve it, and
--hours to cut it further.

Bucketed fields: GEFS stores precipitation, radiation, heat fluxes and cloud
cover over 6-hour buckets (at 3, 9, 15... h the value covers the last 3 h; at
6, 12, 18... h the last 6 h). At --step 3 these are split into plain 3-hour
amounts/means; at --step 6 every column is already a 6-hour value. Max/min
temperature stay as the archive gives them (extreme over the last 3 or 6 h).

Precipitation type: snowfall, snow_water, rain, freezing_rain and
ice_pellets are derived from total precipitation and GEFS's categorical
type flags (crain, csnow, cfrzr, cicep). Each step's precipitation is given
to the type(s) flagged at the end of that step; when several are flagged at
once it is split equally between them (--mixed split, default) or credited
in full to each (--mixed full, which reads only the flag for the requested
type). Snowfall depth uses a fixed snow-to-liquid ratio (--slr, default
10:1); the other types are liquid equivalent. --accumulate plots running
totals from the start of the run instead of per-step amounts.

Requires: dynamical-catalog>=1 (brings icechunk, xarray, zarr, gribberish), matplotlib.

Examples
--------
    python gefs_chiclet.py --lat 35.0 --lon -97.5 --var temperature_2m
    python gefs_chiclet.py --lat 33.75 --lon -84.4 \\
        --var temperature_2m total_precipitation_surface wind_speed_10m --step 6
    python gefs_chiclet.py --lat 44.5 --lon -73.2 \
        --var snowfall freezing_rain rain --accumulate --imperial --slr 12
    python gefs_chiclet.py --lat 40.0 --lon -105.0 --var temperature_2m \\
        --imperial --cmap coolwarm --vmin 0 --vmax 60
    python gefs_chiclet.py --list-vars

Data: NOAA NWS NCEP GEFS data processed by dynamical.org from NOAA Open Data
Dissemination archives (CC BY 4.0).
"""
from __future__ import annotations

import argparse
import time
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

DATASET_ID = "noaa-gefs-forecast-10-day-0-25-degree-virtual"
MODEL = "NOAA GEFS 0.25°"
ATTRIBUTION = ("NOAA NWS NCEP GEFS data processed by dynamical.org from "
               "NOAA Open Data Dissemination archives (CC BY 4.0)")
MAX_HOURS = 240
BUCKET_HOURS = 6  # GEFS accumulation/average buckets reset every 6 h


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
    bucket: str | None = None  # "sum" or "mean": stored over 6 h buckets
    valid_range: tuple[float | None, float | None] = (None, None)  # raw values outside -> NaN
    step_label: bool = False  # label carries the step length ("cloud cover (3 h mean)")
    period_sum: bool = False  # amount per step: "3 h precipitation [mm / 3 h]", or accumulated
    level_kind: str | None = None  # key into LEVELS for fixed precip/snow colour levels
    ptype: str | None = None  # categorical precip-type flag this amount is assigned by
    accumulate: bool = False  # running total from the start of the run
    mixed: str = "split"  # several types flagged at once: "split" equally or "full" to each


# Display settings per variable. Anything in the archive not listed here is
# still plotted, with its native units and a generic colour map.
VARS: dict[str, VarSpec] = {
    "temperature_2m": VarSpec("2 m temperature", "°C", "RdYlBu_r"),
    "dew_point_temperature_2m": VarSpec("2 m dew point", "°C", "BrBG"),
    "maximum_temperature_2m": VarSpec("2 m max temperature (last 3/6 h)", "°C", "RdYlBu_r"),
    "minimum_temperature_2m": VarSpec("2 m min temperature (last 3/6 h)", "°C", "RdYlBu_r"),
    "soil_temperature_0_10cm": VarSpec("0-10 cm soil temperature", "°C", "RdYlBu_r"),
    "relative_humidity_2m": VarSpec("2 m relative humidity", "%", "BrBG"),
    "total_precipitation_surface": VarSpec(
        "precipitation", "mm", "YlGnBu", sequential_from_zero=True, bucket="sum",
        period_sum=True, level_kind="liquid",
    ),
    # Derived: total precipitation assigned by the categorical type flags.
    "snowfall": VarSpec(
        "snowfall ({slr:g}:1 SLR)", "cm", "PuBu", sequential_from_zero=True, period_sum=True,
        level_kind="snow", ptype="categorical_snow_surface",
    ),
    "snow_water": VarSpec(
        "snow (liquid equivalent)", "mm", "PuBu", sequential_from_zero=True, period_sum=True,
        level_kind="liquid", ptype="categorical_snow_surface",
    ),
    "rain": VarSpec(
        "rain", "mm", "YlGnBu", sequential_from_zero=True, period_sum=True,
        level_kind="liquid", ptype="categorical_rain_surface",
    ),
    "freezing_rain": VarSpec(
        "freezing rain (liquid equivalent)", "mm", "RdPu", sequential_from_zero=True,
        period_sum=True, level_kind="liquid", ptype="categorical_freezing_rain_surface",
    ),
    "ice_pellets": VarSpec(
        "ice pellets (liquid equivalent)", "mm", "Oranges", sequential_from_zero=True,
        period_sum=True, level_kind="liquid", ptype="categorical_ice_pellets_surface",
    ),
    "precipitable_water_atmosphere": VarSpec("Precipitable water", "mm", "YlGnBu", sequential_from_zero=True),
    "percent_frozen_precipitation_surface": VarSpec(
        "Percent frozen precipitation", "%", "PuBu", valid_range=(-0.1, None)),
    "pressure_reduced_to_mean_sea_level": VarSpec("MSL pressure", "hPa", "viridis", scale=0.01),
    "pressure_reduced_to_mean_sea_level_eta_model": VarSpec(
        "MSL pressure (Eta reduction)", "hPa", "viridis", scale=0.01),
    "pressure_surface": VarSpec("Surface pressure", "hPa", "viridis", scale=0.01),
    "total_cloud_cover_atmosphere": VarSpec(
        "Total cloud cover ({h} h mean)", "%", "Greys_r", bucket="mean", step_label=True),
    "geopotential_height_cloud_ceiling": VarSpec(
        "Cloud ceiling", "m", "cividis", valid_range=(None, 19000)),
    "visibility_surface": VarSpec("Visibility", "km", "cividis", scale=0.001),
    "convective_available_potential_energy_surface": VarSpec(
        "Surface-based CAPE", "J kg⁻¹", "YlOrRd", sequential_from_zero=True),
    "convective_available_potential_energy_180_0mb": VarSpec(
        "Most-unstable CAPE (lowest 180 hPa)", "J kg⁻¹", "YlOrRd", sequential_from_zero=True),
    "convective_inhibition_surface": VarSpec("Surface-based CIN", "J kg⁻¹", "Blues_r"),
    "convective_inhibition_180_0mb": VarSpec("Most-unstable CIN (lowest 180 hPa)", "J kg⁻¹", "Blues_r"),
    "storm_relative_helicity_3000_0m": VarSpec(
        "0-3 km storm-relative helicity", "m² s⁻²", "PuRd", valid_range=(-2000, 2000)),
    "downward_short_wave_radiation_flux_surface": VarSpec(
        "Downward shortwave ({h} h mean)", "W m⁻²", "inferno", sequential_from_zero=True,
        bucket="mean", step_label=True),
    "downward_long_wave_radiation_flux_surface": VarSpec(
        "Downward longwave ({h} h mean)", "W m⁻²", "magma", bucket="mean", step_label=True),
    "upward_short_wave_radiation_flux_surface": VarSpec(
        "Upward shortwave ({h} h mean)", "W m⁻²", "inferno", sequential_from_zero=True,
        bucket="mean", step_label=True),
    "upward_long_wave_radiation_flux_surface": VarSpec(
        "Upward longwave ({h} h mean)", "W m⁻²", "magma", bucket="mean", step_label=True),
    "upward_long_wave_radiation_flux_top_of_atmosphere": VarSpec(
        "OLR ({h} h mean)", "W m⁻²", "magma", bucket="mean", step_label=True),
    "latent_heat_flux_surface": VarSpec(
        "Latent heat flux ({h} h mean)", "W m⁻²", "BrBG", bucket="mean", step_label=True),
    "sensible_heat_flux_surface": VarSpec(
        "Sensible heat flux ({h} h mean)", "W m⁻²", "RdBu_r", bucket="mean", step_label=True),
    "snow_thickness_surface": VarSpec("Snow depth", "cm", "PuBu", scale=100, sequential_from_zero=True),
    "snow_water_equivalent_surface": VarSpec(
        "Snow water equivalent", "mm", "PuBu", scale=1000, sequential_from_zero=True),
    "volumetric_soil_moisture_0_10cm": VarSpec("0-10 cm soil moisture", "m³ m⁻³", "YlGnBu"),
    "wind_u_10m": VarSpec("10 m U wind", "m s⁻¹", "PuOr"),
    "wind_v_10m": VarSpec("10 m V wind", "m s⁻¹", "PuOr"),
    "wind_gust_surface": VarSpec("Surface wind gust", "m s⁻¹", "YlOrRd", sequential_from_zero=True),
    # Derived from the U and V components.
    "wind_speed_10m": VarSpec(
        "10 m wind speed", "m s⁻¹", "YlOrRd", sequential_from_zero=True,
        sources=("wind_u_10m", "wind_v_10m"),
    ),
}
DIVERGING = {"wind_u_10m", "wind_v_10m", "sensible_heat_flux_surface"}

# Imperial conversions, keyed on the metric display unit: (unit, scale, offset).
# Pressure (hPa = mb), energy, fluxes and percentages keep their units.
IMPERIAL = {
    "°C": ("°F", 1.8, 32.0),
    "mm": ("in", 1 / 25.4, 0.0),
    "cm": ("in", 1 / 2.54, 0.0),
    "m": ("ft", 3.28084, 0.0),
    "km": ("mi", 0.621371, 0.0),
    "m s⁻¹": ("mph", 2.236936, 0.0),
}
PRECIP_TOTAL = "total_precipitation_surface"
PTYPE_FLAGS = (
    "categorical_rain_surface", "categorical_snow_surface",
    "categorical_freezing_rain_surface", "categorical_ice_pellets_surface",
)

# Fixed colour levels for amounts: (kind, imperial, accumulated) -> levels.
# Values below the first level are white.
LEVELS = {
    ("liquid", False, False): (0.1, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30),  # mm
    ("liquid", True, False): (0.01, 0.02, 0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 1, 1.5, 2, 3),  # in
    ("liquid", False, True): (0.1, 1, 2.5, 5, 10, 15, 25, 40, 60, 80, 100, 150),  # mm
    ("liquid", True, True): (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6),  # in
    ("snow", False, False): (0.1, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50),  # cm
    ("snow", True, False): (0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 18),  # in
    ("snow", False, True): (0.1, 1, 2.5, 5, 10, 15, 20, 30, 50, 75, 100, 150),  # cm
    ("snow", True, True): (0.1, 0.5, 1, 2, 3, 4, 6, 8, 12, 18, 24, 36),  # in
}


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
def open_dataset() -> xr.Dataset:
    """Open the archive lazily; storage is resolved from dynamical.org's STAC."""
    import dynamical_catalog

    return dynamical_catalog.open(DATASET_ID, chunks=None)


def set_concurrency(workers: int) -> None:
    """Fetch many whole-field chunks in parallel (zarr's async reader)."""
    import zarr

    zarr.config.set({"async.concurrency": workers})


def wrap_lon(lon: float) -> float:
    """Accept 0..360 or -180..180 and return -180..180 (the archive's convention)."""
    return ((lon + 180.0) % 360.0) - 180.0


def var_sources(name: str, mixed: str = "split") -> tuple[str, ...]:
    """Archive variables needed to plot one (possibly derived) variable."""
    spec = VARS.get(name)
    if spec and spec.ptype:
        flags = PTYPE_FLAGS if mixed == "split" else (spec.ptype,)
        return (PRECIP_TOTAL, *flags)
    if spec and spec.sources:
        return spec.sources
    return (name,)


def raw_sources(names: list[str], mixed: str = "split") -> list[str]:
    out: list[str] = []
    for n in names:
        for s in var_sources(n, mixed):
            if s not in out:
                out.append(s)
    return out


def lead_hours(step: int, max_hours: int) -> np.ndarray:
    """Lead times (h) to read: 0, step, 2*step, ... max_hours."""
    return np.arange(0, max_hours + 1, step)


def read_point(ds: xr.Dataset, sources: list[str], init_time, lat: float, lon: float,
               hours: np.ndarray) -> xr.Dataset:
    """Load (ensemble_member, lead_time) series at the nearest grid point."""
    leads = pd.to_timedelta(hours, unit="h")
    sub = (ds[sources].sel(init_time=init_time).sel(lead_time=leads)
           .sel(latitude=lat, longitude=lon, method="nearest"))
    t0 = time.time()
    out = sub.load()
    n = sub.sizes["ensemble_member"] * sub.sizes["lead_time"] * len(sources)
    print(f"  read {n} fields in {time.time() - t0:.0f} s")
    return out


def run_is_available(ds: xr.Dataset, sources: list[str], init_time, lat: float, lon: float,
                     last_hour: int) -> bool:
    """Cheap probe: is the last needed step present for every member?

    Steps not yet published are NaN without a download, so an incomplete
    run is found before fetching the whole series.
    """
    probe = read_point(ds, sources[:1], init_time, lat, lon, np.array([last_hour]))
    vals = probe[sources[0]].values
    return bool(np.isfinite(vals).mean() >= 0.95)


def find_latest_run(ds: xr.Dataset, sources: list[str], lat: float, lon: float,
                    last_hour: int, allow_partial: bool, lookback: int = 8) -> pd.Timestamp:
    """Walk back from the newest init_time to the newest run with all steps published."""
    inits = ds.init_time.values
    if allow_partial:
        return pd.Timestamp(inits[-1])
    for k in range(1, min(lookback, len(inits)) + 1):
        it = inits[-k]
        print(f"checking run {pd.Timestamp(it):%Y-%m-%d %HZ} ...")
        if run_is_available(ds, sources, it, lat, lon, last_hour):
            if k > 1:
                print(f"note: {pd.Timestamp(inits[-1]):%Y-%m-%d %HZ} run is incomplete; "
                      f"using {pd.Timestamp(it):%Y-%m-%d %HZ}")
            return pd.Timestamp(it)
    raise RuntimeError(f"No complete run found in the last {lookback} init times "
                       "(try --allow-partial or --init).")


def debucket(da: xr.DataArray, kind: str) -> xr.DataArray:
    """Turn GEFS 6 h bucket values into plain 3 h values (3-hourly series only).

    At lead h with h % 6 == 3 the value covers (h-3, h]; at h % 6 == 0 it covers
    (h-6, h]. The second 3 h of each bucket is the 6 h value minus the first
    3 h (sum), or 2 x the 6 h mean minus the first 3 h mean (mean).
    """
    hours = (da.lead_time.values / np.timedelta64(1, "h")).astype(int)
    vals = da.transpose("ensemble_member", "lead_time").values.copy()
    out = vals.copy()
    for j, h in enumerate(hours):
        if h > 0 and h % BUCKET_HOURS == 0:
            prev = np.where(hours == h - 3)[0]
            if prev.size:
                first = vals[:, prev[0]]
                out[:, j] = vals[:, j] - first if kind == "sum" else 2 * vals[:, j] - first
            else:
                out[:, j] = np.nan
    if kind == "sum":
        out = np.where(out < 0, 0.0, out)  # GRIB packing noise
    return xr.DataArray(out, dims=("ensemble_member", "lead_time"),
                        coords={"ensemble_member": da.ensemble_member, "lead_time": da.lead_time},
                        attrs=da.attrs)


def display_spec(
    name: str, step: int, native_units: str = "", imperial: bool = False, cmap: str | None = None,
    vmin: float | None = None, vmax: float | None = None, accumulate: bool = False,
    slr: float = 10.0, mixed: str = "split",
) -> VarSpec:
    """The VarSpec to plot with: built-in settings plus the user's unit, colour and range choices."""
    spec = VARS.get(name) or VarSpec(name.replace("_", " "), native_units, "viridis")
    if spec.level_kind == "snow":
        # liquid mm -> snow cm at the given snow-to-liquid ratio
        spec = replace(spec, scale=spec.scale * slr / 10.0, label=spec.label.format(slr=slr))
    if imperial and spec.units in IMPERIAL:
        units, a, b = IMPERIAL[spec.units]
        spec = replace(spec, units=units, scale=spec.scale * a, offset=spec.offset * a + b)
    if spec.level_kind:
        spec = replace(spec, levels=LEVELS[(spec.level_kind, imperial, accumulate and spec.period_sum)])
    if spec.period_sum:
        if accumulate:
            spec = replace(spec, label=f"Accumulated {spec.label} since init", accumulate=True)
        else:
            spec = replace(spec, label=f"{step} h {spec.label}", units=f"{spec.units} / {step} h")
    if spec.step_label:
        spec = replace(spec, label=spec.label.format(h=step))
    spec = replace(spec, mixed=mixed)
    if cmap:
        spec = replace(spec, cmap=cmap)
    if vmin is not None or vmax is not None:
        spec = replace(spec, vmin=vmin, vmax=vmax, levels=())  # a user range replaces fixed levels
    return spec


def precip_by_type(point: xr.Dataset, spec: VarSpec, step: int) -> xr.DataArray:
    """Per-step precipitation (mm) credited to spec.ptype by the categorical flags."""
    total = point[PRECIP_TOTAL].transpose("ensemble_member", "lead_time")
    if step == 3:
        total = debucket(total, "sum")
    flag = point[spec.ptype].transpose("ensemble_member", "lead_time")
    if spec.mixed == "split":
        n_types = sum(point[f].transpose("ensemble_member", "lead_time") for f in PTYPE_FLAGS)
        share = xr.where(n_types > 0, flag / n_types.where(n_types > 0), 0.0)
    else:
        share = flag
    return (total * share).where(total.notnull())


def accumulate_steps(da: xr.DataArray) -> xr.DataArray:
    """Running total along lead time; missing steps count as zero, but stay NaN in the plot.

    Lead 0 (no precipitation period yet) starts the total at 0.
    """
    vals = da.values
    acc = np.nancumsum(np.nan_to_num(vals, nan=0.0), axis=1)
    lead0 = da.lead_time.values == np.timedelta64(0, "s")
    acc = np.where(np.isnan(vals) & ~lead0[None, :], np.nan, acc)
    return da.copy(data=acc)


def derive(point: xr.Dataset, name: str, spec: VarSpec, step: int) -> xr.DataArray:
    """Return the requested variable (raw or derived) in display units, dims (member, lead)."""
    if spec.ptype:
        da = precip_by_type(point, spec, step)
    elif spec.sources:
        u, v = (point[s] for s in spec.sources)
        da = np.hypot(u, v)
    else:
        da = point[name]
    lo, hi = spec.valid_range
    if lo is not None:
        da = da.where(da >= lo)
    if hi is not None:
        da = da.where(da <= hi)
    if spec.bucket and step == 3:
        da = debucket(da, spec.bucket)
    da = (da * spec.scale + spec.offset).transpose("ensemble_member", "lead_time")
    if spec.accumulate:
        da = accumulate_steps(da)
    return da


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
            levels = np.unique(np.concatenate([[lo], levels[levels >= lo]]))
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
    members = da.values  # (31, nlead)
    with warnings.catch_warnings():  # all-NaN columns (e.g. precip at lead 0) stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(members, axis=0, keepdims=True)
    cmap, norm = make_norm(name, members, spec, spec.cmap, nlev)

    # Column edges in date space, centred on each valid time.
    x = mdates.date2num(valid_times.to_pydatetime())
    dx = np.diff(x).mean() if len(x) > 1 else 0.125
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


def make_figure(point: xr.Dataset, names: list[str], specs: dict[str, VarSpec], step: int,
                init: pd.Timestamp, req_lat: float, req_lon: float, out: Path,
                location: str | None, nlev: int = 12, values: str | None = None,
                decimals: int | None = None):
    valid = pd.DatetimeIndex(init + pd.to_timedelta(point.lead_time.values))

    ncol = len(valid)
    width = min(max(8.0, 0.22 * ncol + 3), 22)
    fig_h_panel = 4.6
    if values == "all":  # room for a number in every cell
        width = 0.36 * ncol + 3
        fig_h_panel = 0.16 * (point.sizes["ensemble_member"] + 3)
    fig, axes = plt.subplots(
        len(names), 2, figsize=(width, fig_h_panel * len(names) + 0.8),
        gridspec_kw=dict(width_ratios=[1, 0.015]), squeeze=False, layout="constrained",
    )
    for (ax, cax), name in zip(axes, names):
        plot_panel(ax, cax, derive(point, name, specs[name], step), name, specs[name], valid,
                   mean_gap=0.8, nlev=nlev, values=values, decimals=decimals)

    pad = step / 48  # half a column, in days
    for ax, _ in axes:
        ax.set_xlim(mdates.date2num(valid[0]) - pad, mdates.date2num(valid[-1]) + pad)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d %b"))
        ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
        ax.tick_params(axis="x", labelsize=8)
    axes[-1][0].set_xlabel("valid time (UTC)")

    g_lat, g_lon = float(point.latitude), float(point.longitude)
    where = f"{location} · " if location else ""
    fig.suptitle(
        f"{MODEL} ENS · init {init:%Y-%m-%d %H} UTC · {where}"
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
    p.add_argument("--hours", type=int, default=MAX_HOURS,
                   help=f"max lead time to plot (h), default {MAX_HOURS}")
    p.add_argument("--step", type=int, choices=(3, 6), default=3,
                   help="column spacing in hours; 6 reads half as much data (default 3)")
    p.add_argument("--init", help="init time to use instead of the latest, e.g. 2026-12-15T12")
    p.add_argument("--allow-partial", action="store_true",
                   help="use the newest run even if it is still arriving (missing cells grey)")
    p.add_argument("--workers", type=int, default=64,
                   help="concurrent field downloads (default 64)")
    p.add_argument("--name", help="optional place name for the title")
    p.add_argument("--out", type=Path, help="output PNG (default: gefs_chiclet_<vars>_<site or lat_lon>_<init>.png)")
    p.add_argument("--csv", action="store_true", help="also write the plotted values to CSV")
    p.add_argument("--imperial", action="store_true",
                   help="°F, inches, mph, ft, miles (pressure stays hPa/mb)")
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
    p.add_argument("--accumulate", action="store_true",
                   help="precipitation and precip-type amounts as running totals since init")
    p.add_argument("--slr", type=float, default=10.0,
                   help="snow-to-liquid ratio for snowfall depth (default 10, i.e. 10:1)")
    p.add_argument("--mixed", choices=("split", "full"), default="split",
                   help="when several precip types are flagged at once: split the amount equally "
                        "(default; reads all four flags) or credit it in full to each (reads one)")
    p.add_argument("--list-vars", action="store_true", help="list variables and exit")
    a = p.parse_args(argv)

    if a.list_vars:
        ds = open_dataset()
        print("archive variables:")
        for v in sorted(ds.data_vars):
            print(f"  {v:50s} {ds[v].attrs.get('units', '')}")
        print("derived:")
        for v, s in VARS.items():
            if s.sources or s.ptype:
                print(f"  {v:50s} from {', '.join(var_sources(v))}")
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
    if not a.step <= a.hours <= MAX_HOURS:
        p.error(f"--hours must be within {a.step}..{MAX_HOURS}")
    if a.nlevels < 2:
        p.error("--nlevels must be at least 2")
    if a.workers < 1:
        p.error("--workers must be at least 1")
    if a.slr <= 0:
        p.error("--slr must be positive")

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

    hours = lead_hours(a.step, a.hours - a.hours % a.step)
    lon = wrap_lon(a.lon)
    set_concurrency(a.workers)
    ds = open_dataset()
    sources = raw_sources(a.var, a.mixed)
    unknown = [s for s in sources if s not in ds.data_vars]
    if unknown:
        p.error(f"unknown variable(s): {', '.join(unknown)} (see --list-vars)")

    if a.init:
        init = pd.Timestamp(a.init)
    else:
        init = find_latest_run(ds, sources, a.lat, lon, int(hours[-1]), a.allow_partial)
    n_fields = len(sources) * ds.sizes["ensemble_member"] * len(hours)
    print(f"reading {n_fields} fields for run {init:%Y-%m-%d %HZ} "
          f"({len(sources)} variable(s) x {ds.sizes['ensemble_member']} members x {len(hours)} steps) ...")
    point = read_point(ds, sources, init, a.lat, lon, hours)

    specs = {
        name: display_spec(name, a.step, point[name].attrs.get("units", "") if name in point else "",
                           a.imperial, cm, lo, hi, a.accumulate, a.slr, a.mixed)
        for name, cm, lo, hi in zip(a.var, cmaps, vmins, vmaxs)
    }
    where = site_tag or f"{a.lat:.2f}_{lon:.2f}"
    out = a.out or Path(f"gefs_chiclet_{'-'.join(a.var)}_{where}_{init:%Y%m%d%H}.png")
    make_figure(point, a.var, specs, a.step, init, a.lat, lon, out, a.name, a.nlevels,
                a.values, a.decimals)
    print(f"wrote {out}")

    if a.csv:
        frames = []
        for name in a.var:
            df = derive(point, name, specs[name], a.step).to_pandas().T  # rows lead, cols member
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
