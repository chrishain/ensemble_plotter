#!/usr/bin/env python
"""Chiclet plot of ECMWF IFS ENS 0.25° forecasts at a point, from dynamical.org.

For a user-defined latitude/longitude and one or more variables, this reads
the most recent complete IFS ENS run (51 members: control + 50 perturbed,
00 and 12 UTC runs out to 360 h) from dynamical.org's "ECMWF IFS ENS
forecast, 15 day, 0.25 degree, virtual" archive and draws, per variable, a
grid of coloured cells: one row per ensemble member (control first) plus an
ensemble-mean row at the bottom, one column per forecast step.

Steps: the archive is 3-hourly to 144 h and 6-hourly from 144 to 360 h. The
default (--step 6) plots every 6 h all the way out. --step 3 plots every
3 h to 144 h and every 6 h after that, so the columns widen at 144 h.

Data volume: this archive is map-optimized. Each stored chunk is one whole
global field for one member and step, so a point series needs every
(member, step) field: about 3,100 GRIB messages per variable at --step 6
(about 4,300 at --step 3). They are fetched concurrently (--workers), but
expect a few minutes and a few GB of download per variable. Use --hours to
cut it.

Accumulations: precipitation, snowfall, radiation and runoff are stored as
run totals since initialisation. They are plotted as the amount (or mean
flux, for radiation) over each column's step, or with --accumulate as the
running total since init.

Precipitation type: snowfall and snow_water come straight from ECMWF's
snowfall water equivalent (sf). The liquid part (total minus snowfall) is
split into rain, freezing_rain and ice_pellets by the precipitation-type
code (ptype) at the end of each step. Snowfall depth uses a fixed
snow-to-liquid ratio (--slr, default 10:1).

Pressure levels: request <variable>_<level>hPa, e.g. temperature_850hPa,
geopotential_height_500hPa, wind_speed_250hPa, relative_humidity_700hPa.

Requires: dynamical-catalog>=1 (brings icechunk, xarray, zarr, gribberish), matplotlib.

Examples
--------
    python ifs_chiclet.py --lat 51.5 --lon -0.1 --var temperature_2m
    python ifs_chiclet.py --lat 40.0 --lon -105.0 \\
        --var temperature_2m total_precipitation wind_speed_10m --imperial
    python ifs_chiclet.py --lat 44.5 --lon -73.2 \\
        --var snowfall freezing_rain rain --accumulate --imperial --slr 12
    python ifs_chiclet.py --lat 35.0 --lon -97.5 --var temperature_850hPa geopotential_height_500hPa
    python ifs_chiclet.py --list-vars

Data: ECMWF IFS ENS forecast data processed by dynamical.org from ECMWF Open
Data (CC BY 4.0 and ECMWF Terms of Use).
"""
from __future__ import annotations

import argparse
import re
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

DATASET_ID = "ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual"
MODEL = "ECMWF IFS ENS 0.25°"
ATTRIBUTION = ("ECMWF IFS ENS forecast data processed by dynamical.org from ECMWF Open Data "
               "(CC BY 4.0 and ECMWF Terms of Use)")
MAX_HOURS = 360
FINE_UNTIL = 144  # 3-hourly steps up to here, 6-hourly after
PL_PATTERN = re.compile(r"^(?P<var>.+)_(?P<level>\d+)hPa$")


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
    run_total: str | None = None  # "sum" (amount) or "mean" (flux): stored as run totals
    period_sum: bool = False  # amount per step, labelled with the step, or accumulated
    level_kind: str | None = None  # key into LEVELS for fixed precip/snow colour levels
    ptype: str | None = None  # derived precip-type amount: snow, rain, freezing_rain, ice_pellets
    accumulate: bool = False  # running total from the start of the run
    diverging: bool = False  # colour scale symmetric about zero


PRECIP_TOTAL = "total_precipitation_run_total_surface"
SNOW_TOTAL = "snowfall_water_equivalent_run_total_surface"
PTYPE_CODE = "categorical_precipitation_type_surface"
# ECMWF ptype codes (flag_values in the archive) that pick out each liquid type.
# Everything else that is liquid (rain, drizzle, thunderstorm, rain/snow mix...) counts as rain.
FREEZING_CODES = (3, 12)  # freezing rain, freezing drizzle
ICE_PELLET_CODES = (8,)  # ice pellets

# Display settings per surface variable. Anything in the archive not listed here
# is still plotted, with its native units and a generic colour map.
VARS: dict[str, VarSpec] = {
    "temperature_2m": VarSpec("2 m temperature", "°C", "RdYlBu_r"),
    "dew_point_temperature_2m": VarSpec("2 m dew point", "°C", "BrBG"),
    "maximum_temperature_2m": VarSpec("2 m max temperature (since previous step)", "°C", "RdYlBu_r"),
    "minimum_temperature_2m": VarSpec("2 m min temperature (since previous step)", "°C", "RdYlBu_r"),
    "skin_temperature_surface": VarSpec("Skin temperature", "°C", "RdYlBu_r"),
    "soil_temperature_layer_1": VarSpec("Soil temperature (level 1)", "°C", "RdYlBu_r"),
    "soil_temperature_layer_2": VarSpec("Soil temperature (level 2)", "°C", "RdYlBu_r"),
    "soil_temperature_layer_3": VarSpec("Soil temperature (level 3)", "°C", "RdYlBu_r"),
    "soil_temperature_layer_4": VarSpec("Soil temperature (level 4)", "°C", "RdYlBu_r"),
    "volumetric_soil_moisture_layer_1": VarSpec("Soil moisture (level 1)", "m³ m⁻³", "YlGnBu"),
    "volumetric_soil_moisture_layer_2": VarSpec("Soil moisture (level 2)", "m³ m⁻³", "YlGnBu"),
    "volumetric_soil_moisture_layer_3": VarSpec("Soil moisture (level 3)", "m³ m⁻³", "YlGnBu"),
    "volumetric_soil_moisture_layer_4": VarSpec("Soil moisture (level 4)", "m³ m⁻³", "YlGnBu"),
    # Derived: relative humidity from temperature and dew point (Magnus formula).
    "relative_humidity_2m": VarSpec(
        "2 m relative humidity", "%", "BrBG",
        sources=("temperature_2m", "dew_point_temperature_2m"),
    ),
    "total_precipitation_run_total_surface": VarSpec(
        "precipitation", "mm", "YlGnBu", sequential_from_zero=True, run_total="sum",
        period_sum=True, level_kind="liquid",
    ),
    "convective_precipitation_run_total_surface": VarSpec(
        "convective precipitation", "mm", "YlGnBu", sequential_from_zero=True, run_total="sum",
        period_sum=True, level_kind="liquid",
    ),
    "snowfall_water_equivalent_run_total_surface": VarSpec(
        "snowfall (liquid equivalent)", "mm", "PuBu", sequential_from_zero=True, run_total="sum",
        period_sum=True, level_kind="liquid",
    ),
    "runoff_water_equivalent_run_total_surface": VarSpec(
        "runoff", "mm", "YlGnBu", sequential_from_zero=True, run_total="sum", period_sum=True,
    ),
    # Derived precipitation types.
    "snowfall": VarSpec(
        "snowfall ({slr:g}:1 SLR)", "cm", "PuBu", sequential_from_zero=True, period_sum=True,
        level_kind="snow", ptype="snow",
    ),
    "snow_water": VarSpec(
        "snow (liquid equivalent)", "mm", "PuBu", sequential_from_zero=True, period_sum=True,
        level_kind="liquid", ptype="snow",
    ),
    "rain": VarSpec(
        "rain", "mm", "YlGnBu", sequential_from_zero=True, period_sum=True,
        level_kind="liquid", ptype="rain",
    ),
    "freezing_rain": VarSpec(
        "freezing rain (liquid equivalent)", "mm", "RdPu", sequential_from_zero=True,
        period_sum=True, level_kind="liquid", ptype="freezing_rain",
    ),
    "ice_pellets": VarSpec(
        "ice pellets (liquid equivalent)", "mm", "Oranges", sequential_from_zero=True,
        period_sum=True, level_kind="liquid", ptype="ice_pellets",
    ),
    "precipitation_rate_surface": VarSpec(
        "Precipitation rate (instantaneous)", "mm h⁻¹", "YlGnBu", scale=3600,
        sequential_from_zero=True),
    "precipitable_water_atmosphere": VarSpec("Precipitable water", "mm", "YlGnBu", sequential_from_zero=True),
    "total_column_water_atmosphere": VarSpec("Total column water", "mm", "YlGnBu", sequential_from_zero=True),
    "total_column_cloud_liquid_water_atmosphere": VarSpec(
        "Total column cloud liquid water", "mm", "Blues", sequential_from_zero=True),
    "total_column_cloud_ice_water_atmosphere": VarSpec(
        "Total column cloud ice water", "mm", "Blues", sequential_from_zero=True),
    "total_column_rain_water_atmosphere": VarSpec(
        "Total column rain water", "mm", "Blues", sequential_from_zero=True),
    "pressure_reduced_to_mean_sea_level": VarSpec("MSL pressure", "hPa", "viridis", scale=0.01),
    "pressure_surface": VarSpec("Surface pressure", "hPa", "viridis", scale=0.01),
    "total_cloud_cover_atmosphere": VarSpec("Total cloud cover", "%", "Greys_r"),
    "low_cloud_cover": VarSpec("Low cloud cover", "%", "Greys_r"),
    "medium_cloud_cover": VarSpec("Medium cloud cover", "%", "Greys_r"),
    "high_cloud_cover": VarSpec("High cloud cover", "%", "Greys_r"),
    "convective_available_potential_energy_surface": VarSpec(
        "CAPE", "J kg⁻¹", "YlOrRd", sequential_from_zero=True),
    "most_unstable_convective_available_potential_energy_surface": VarSpec(
        "Most-unstable CAPE", "J kg⁻¹", "YlOrRd", sequential_from_zero=True),
    "downward_short_wave_radiation_run_total_surface": VarSpec(
        "Downward shortwave (step mean)", "W m⁻²", "inferno", sequential_from_zero=True,
        run_total="mean"),
    "downward_long_wave_radiation_run_total_surface": VarSpec(
        "Downward longwave (step mean)", "W m⁻²", "magma", run_total="mean"),
    "net_short_wave_radiation_run_total_surface": VarSpec(
        "Net shortwave at surface (step mean)", "W m⁻²", "inferno", sequential_from_zero=True,
        run_total="mean"),
    "net_long_wave_radiation_run_total_surface": VarSpec(
        "Net longwave at surface (step mean)", "W m⁻²", "magma", run_total="mean"),
    "net_long_wave_radiation_run_total_atmosphere_top": VarSpec(
        "Top net longwave, i.e. −OLR (step mean)", "W m⁻²", "magma", run_total="mean"),
    "eastward_turbulent_surface_stress_run_total_surface": VarSpec(
        "Eastward surface stress (step mean)", "N m⁻²", "PuOr", run_total="mean", diverging=True),
    "northward_turbulent_surface_stress_run_total_surface": VarSpec(
        "Northward surface stress (step mean)", "N m⁻²", "PuOr", run_total="mean", diverging=True),
    "snow_water_equivalent_surface": VarSpec(
        "Snow water equivalent", "mm", "PuBu", scale=1000, sequential_from_zero=True),
    "snow_density_surface": VarSpec("Snow density", "kg m⁻³", "PuBu"),
    "snow_albedo_surface": VarSpec("Snow albedo", "%", "Greys_r"),
    "sea_ice_thickness_surface": VarSpec("Sea ice thickness", "m", "Blues", sequential_from_zero=True),
    "wind_u_10m": VarSpec("10 m U wind", "m s⁻¹", "PuOr", diverging=True),
    "wind_v_10m": VarSpec("10 m V wind", "m s⁻¹", "PuOr", diverging=True),
    "wind_u_100m": VarSpec("100 m U wind", "m s⁻¹", "PuOr", diverging=True),
    "wind_v_100m": VarSpec("100 m V wind", "m s⁻¹", "PuOr", diverging=True),
    "wind_gust_10m": VarSpec("10 m wind gust (max since previous step)", "m s⁻¹", "YlOrRd",
                             sequential_from_zero=True),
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
# Short aliases for the long run-total names.
ALIASES = {
    "total_precipitation": PRECIP_TOTAL,
    "convective_precipitation": "convective_precipitation_run_total_surface",
}

# Pressure-level variables, requested as <name>_<level>hPa. "{p}" is the level.
PL_VARS: dict[str, VarSpec] = {
    "temperature": VarSpec("{p} hPa temperature", "°C", "RdYlBu_r"),
    "geopotential_height": VarSpec("{p} hPa geopotential height", "dam", "viridis", scale=0.1),
    "geopotential": VarSpec("{p} hPa geopotential", "m² s⁻²", "viridis"),
    "relative_humidity": VarSpec("{p} hPa relative humidity", "%", "BrBG"),
    "specific_humidity": VarSpec("{p} hPa specific humidity", "g kg⁻¹", "BrBG", scale=1000),
    "vertical_velocity": VarSpec("{p} hPa vertical velocity (ω)", "Pa s⁻¹", "RdBu", diverging=True),
    "divergence": VarSpec("{p} hPa divergence", "10⁻⁵ s⁻¹", "RdBu_r", scale=1e5, diverging=True),
    "relative_vorticity": VarSpec("{p} hPa relative vorticity", "10⁻⁵ s⁻¹", "RdBu_r", scale=1e5,
                                  diverging=True),
    "wind_u": VarSpec("{p} hPa U wind", "m s⁻¹", "PuOr", diverging=True),
    "wind_v": VarSpec("{p} hPa V wind", "m s⁻¹", "PuOr", diverging=True),
    "wind_speed": VarSpec("{p} hPa wind speed", "m s⁻¹", "YlOrRd", sequential_from_zero=True,
                          sources=("wind_u", "wind_v")),
}

# Imperial conversions, keyed on the metric display unit: (unit, scale, offset).
# Pressure (hPa = mb), energy, fluxes and percentages keep their units.
IMPERIAL = {
    "°C": ("°F", 1.8, 32.0),
    "mm": ("in", 1 / 25.4, 0.0),
    "mm h⁻¹": ("in h⁻¹", 1 / 25.4, 0.0),
    "cm": ("in", 1 / 2.54, 0.0),
    "m": ("ft", 3.28084, 0.0),
    "m s⁻¹": ("mph", 2.236936, 0.0),
}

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
# Variable names
# --------------------------------------------------------------------------
def canonical(name: str) -> str:
    return ALIASES.get(name, name)


def split_pl(name: str) -> tuple[str, int] | None:
    """'temperature_850hPa' -> ('temperature', 850); None for surface variables."""
    m = PL_PATTERN.match(name)
    return (m["var"], int(m["level"])) if m else None


def var_sources(name: str) -> tuple[str, ...]:
    """Stored variables (surface names, or <var>_<level>hPa) needed for one requested variable."""
    name = canonical(name)
    pl = split_pl(name)
    if pl:
        base, level = pl
        spec = PL_VARS.get(base)
        if spec and spec.sources:
            return tuple(f"{s}_{level}hPa" for s in spec.sources)
        return (name,)
    spec = VARS.get(name)
    if spec and spec.ptype == "snow":
        return (SNOW_TOTAL,)
    if spec and spec.ptype:
        return (PRECIP_TOTAL, SNOW_TOTAL, PTYPE_CODE)
    if spec and spec.sources:
        return spec.sources
    return (name,)


def raw_sources(names: list[str]) -> list[str]:
    out: list[str] = []
    for n in names:
        for s in var_sources(n):
            if s not in out:
                out.append(s)
    return out


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
def open_dataset(group: str | None = None) -> xr.Dataset:
    """Open the archive lazily; storage is resolved from dynamical.org's STAC."""
    import dynamical_catalog

    if group:
        return dynamical_catalog.open(DATASET_ID, group=group, chunks=None)
    return dynamical_catalog.open(DATASET_ID, chunks=None)


def set_concurrency(workers: int) -> None:
    """Fetch many whole-field chunks in parallel (zarr's async reader)."""
    import zarr

    zarr.config.set({"async.concurrency": workers})


def wrap_lon(lon: float) -> float:
    """Accept 0..360 or -180..180 and return -180..180 (the archive's convention)."""
    return ((lon + 180.0) % 360.0) - 180.0


def lead_hours(step: int, max_hours: int, available: np.ndarray | None = None) -> np.ndarray:
    """Lead times (h) to read: every `step` h, but never finer than 6 h beyond 144 h."""
    hours = [h for h in range(0, max_hours + 1, step) if h <= FINE_UNTIL or h % 6 == 0]
    hours = np.array(hours)
    if available is not None:
        hours = hours[np.isin(hours, available)]
    return hours


class Archive:
    """The surface and pressure-level groups, opened only when needed."""

    def __init__(self):
        self._sfc: xr.Dataset | None = None
        self._pl: xr.Dataset | None = None

    @property
    def sfc(self) -> xr.Dataset:
        if self._sfc is None:
            self._sfc = open_dataset()
        return self._sfc

    @property
    def pl(self) -> xr.Dataset:
        if self._pl is None:
            self._pl = open_dataset("pressure_level")
        return self._pl

    def unknown(self, sources: list[str]) -> list[str]:
        bad = []
        for s in sources:
            pl = split_pl(s)
            if pl:
                base, level = pl
                if base not in self.pl.data_vars or level not in self.pl.pressure_level.values:
                    bad.append(s)
            elif s not in self.sfc.data_vars:
                bad.append(s)
        return bad

    def field(self, source: str) -> xr.DataArray:
        pl = split_pl(source)
        if pl:
            base, level = pl
            return self.pl[base].sel(pressure_level=level, drop=True).rename(source)
        return self.sfc[source]


def read_point(arc: Archive, sources: list[str], init_time, lat: float, lon: float,
               hours: np.ndarray) -> xr.Dataset:
    """Load (ensemble_member, lead_time) series at the nearest grid point."""
    leads = pd.to_timedelta(hours, unit="h")
    arrays = []
    for s in sources:
        da = (arc.field(s).sel(init_time=init_time).sel(lead_time=leads)
              .sel(latitude=lat, longitude=lon, method="nearest"))
        arrays.append(da.drop_vars("init_time", errors="ignore"))
    sub = xr.merge(arrays, compat="override", join="exact")
    t0 = time.time()
    out = sub.load()
    n = sub.sizes["ensemble_member"] * sub.sizes["lead_time"] * len(sources)
    print(f"  read {n} fields in {time.time() - t0:.0f} s")
    return out


def run_is_available(arc: Archive, sources: list[str], init_time, lat: float, lon: float,
                     last_hour: int) -> bool:
    """Cheap probe: is the last needed step present for every member?

    Steps not yet published are NaN without a download, so an incomplete
    run is found before fetching the whole series.
    """
    probe = read_point(arc, sources[:1], init_time, lat, lon, np.array([last_hour]))
    vals = probe[sources[0]].values
    return bool(np.isfinite(vals).mean() >= 0.95)


def find_latest_run(arc: Archive, sources: list[str], lat: float, lon: float,
                    last_hour: int, allow_partial: bool, lookback: int = 6) -> pd.Timestamp:
    """Walk back from the newest init_time to the newest run with all steps published."""
    inits = arc.sfc.init_time.values
    if allow_partial:
        return pd.Timestamp(inits[-1])
    for k in range(1, min(lookback, len(inits)) + 1):
        it = inits[-k]
        print(f"checking run {pd.Timestamp(it):%Y-%m-%d %HZ} ...")
        if run_is_available(arc, sources, it, lat, lon, last_hour):
            if k > 1:
                print(f"note: {pd.Timestamp(inits[-1]):%Y-%m-%d %HZ} run is incomplete; "
                      f"using {pd.Timestamp(it):%Y-%m-%d %HZ}")
            return pd.Timestamp(it)
    raise RuntimeError(f"No complete run found in the last {lookback} init times "
                       "(try --allow-partial or --init).")


# --------------------------------------------------------------------------
# Conversions
# --------------------------------------------------------------------------
def step_seconds(da: xr.DataArray) -> np.ndarray:
    """Length of each column's step in seconds (NaN for lead 0)."""
    lead_s = da.lead_time.values / np.timedelta64(1, "s")
    dt = np.diff(lead_s, prepend=np.nan)
    return dt


def per_step(da: xr.DataArray, kind: str) -> xr.DataArray:
    """Run total since init -> amount over each step ("sum") or mean flux over it ("mean").

    Lead 0 has no preceding step and is NaN.
    """
    da = da.transpose("ensemble_member", "lead_time")
    vals = da.values
    out = np.diff(vals, axis=1, prepend=np.nan)
    if kind == "sum":
        out = np.where(out < 0, 0.0, out)  # GRIB packing noise
    else:
        out = out / step_seconds(da)[None, :]
    return da.copy(data=out)


def since_init(da: xr.DataArray) -> xr.DataArray:
    """Run total since init, starting from 0 at lead 0."""
    da = da.transpose("ensemble_member", "lead_time")
    lead0 = da.lead_time.values == np.timedelta64(0, "s")
    vals = np.where(lead0[None, :] & np.isnan(da.values), 0.0, da.values)
    return da.copy(data=vals)


def step_text(hours: np.ndarray) -> str:
    """'6 h' for evenly spaced columns, else '3 h / 6 h'."""
    d = np.unique(np.diff(hours))
    return f"{d[0]} h" if d.size == 1 else " / ".join(f"{x} h" for x in d)


def display_spec(
    name: str, step_txt: str, native_units: str = "", imperial: bool = False,
    cmap: str | None = None, vmin: float | None = None, vmax: float | None = None,
    accumulate: bool = False, slr: float = 10.0,
) -> VarSpec:
    """The VarSpec to plot with: built-in settings plus the user's unit, colour and range choices."""
    name = canonical(name)
    pl = split_pl(name)
    if pl:
        base, level = pl
        spec = PL_VARS.get(base) or VarSpec("{p} hPa " + base.replace("_", " "), native_units, "viridis")
        spec = replace(spec, label=spec.label.format(p=level))
    else:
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
        elif "/" in step_txt:
            spec = replace(spec, label=f"{spec.label} per step ({step_txt})", units=f"{spec.units} / step")
        else:
            spec = replace(spec, label=f"{step_txt} {spec.label}", units=f"{spec.units} / {step_txt}")
    if cmap:
        spec = replace(spec, cmap=cmap)
    if vmin is not None or vmax is not None:
        spec = replace(spec, vmin=vmin, vmax=vmax, levels=())  # a user range replaces fixed levels
    return spec


def precip_by_type(point: xr.Dataset, spec: VarSpec) -> xr.DataArray:
    """Per-step amount (mm) of one precipitation type.

    Snow is ECMWF's snowfall water equivalent. The liquid remainder (total
    minus snowfall) goes to freezing rain, ice pellets or rain according to
    the ptype code at the end of the step.
    """
    snow = per_step(point[SNOW_TOTAL], "sum")
    if spec.ptype == "snow":
        return snow
    total = per_step(point[PRECIP_TOTAL], "sum")
    liquid = (total - snow).clip(min=0.0)
    code = point[PTYPE_CODE].transpose("ensemble_member", "lead_time")
    is_frz = code.isin(FREEZING_CODES)
    is_pel = code.isin(ICE_PELLET_CODES)
    pick = {"freezing_rain": is_frz, "ice_pellets": is_pel, "rain": ~(is_frz | is_pel)}[spec.ptype]
    return xr.where(pick, liquid, 0.0).where(liquid.notnull() & code.notnull())


def accumulate_steps(da: xr.DataArray) -> xr.DataArray:
    """Running total along lead time; missing steps count as zero, but stay NaN in the plot."""
    vals = da.values
    acc = np.nancumsum(np.nan_to_num(vals, nan=0.0), axis=1)
    lead0 = da.lead_time.values == np.timedelta64(0, "s")
    acc = np.where(np.isnan(vals) & ~lead0[None, :], np.nan, acc)
    return da.copy(data=acc)


def relative_humidity(t_c: xr.DataArray, td_c: xr.DataArray) -> xr.DataArray:
    """RH (%) from temperature and dew point in °C (Magnus, over water)."""
    a, b = 17.625, 243.04
    rh = 100 * np.exp(a * td_c / (b + td_c) - a * t_c / (b + t_c))
    return rh.clip(max=100.0)


def derive(point: xr.Dataset, name: str, spec: VarSpec) -> xr.DataArray:
    """Return the requested variable (raw or derived) in display units, dims (member, lead)."""
    name = canonical(name)
    sources = var_sources(name)
    if spec.ptype:
        da = accumulate_steps(precip_by_type(point, spec)) if spec.accumulate else precip_by_type(point, spec)
    elif name == "relative_humidity_2m":
        da = relative_humidity(*(point[s] for s in sources))
    elif len(sources) == 2:  # wind speed from U and V
        u, v = (point[s] for s in sources)
        da = np.hypot(u, v)
    else:
        da = point[sources[0]]
        if spec.run_total:
            da = since_init(da) if (spec.accumulate and spec.run_total == "sum") else per_step(da, spec.run_total)
    return (da * spec.scale + spec.offset).transpose("ensemble_member", "lead_time")


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def make_norm(data: np.ndarray, spec: VarSpec, cmap_name: str, nlev: int = 12):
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
    elif spec.diverging:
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


def column_edges(x: np.ndarray) -> np.ndarray:
    """Cell edges for possibly uneven column centres (3-hourly then 6-hourly)."""
    if len(x) == 1:
        return np.array([x[0] - 0.125, x[0] + 0.125])
    mid = (x[:-1] + x[1:]) / 2
    return np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])


def plot_panel(ax, cax, da: xr.DataArray, spec: VarSpec, valid_times: pd.DatetimeIndex,
               mean_gap: float, nlev: int = 12, values: str | None = None,
               decimals: int | None = None):
    members = da.values  # (51, nlead)
    with warnings.catch_warnings():  # all-NaN columns (e.g. precip at lead 0) stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(members, axis=0, keepdims=True)
    cmap, norm = make_norm(members, spec, spec.cmap, nlev)

    x = mdates.date2num(valid_times.to_pydatetime())
    xe = column_edges(x)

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

    ax.set_xlim(xe[0], xe[-1])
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


def make_figure(point: xr.Dataset, names: list[str], specs: dict[str, VarSpec],
                init: pd.Timestamp, req_lat: float, req_lon: float, out: Path,
                location: str | None, nlev: int = 12, values: str | None = None,
                decimals: int | None = None):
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
    for (ax, cax), name in zip(axes, names):
        plot_panel(ax, cax, derive(point, name, specs[name]), specs[name], valid,
                   mean_gap=0.8, nlev=nlev, values=values, decimals=decimals)

    for ax, _ in axes:
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d %b"))
        ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
        ax.tick_params(axis="x", labelsize=8)
    axes[-1][0].set_xlabel("valid time (UTC)")

    g_lat, g_lon = float(point.latitude), float(point.longitude)
    where = f"{location} · " if location else ""
    fig.suptitle(
        f"{MODEL} · init {init:%Y-%m-%d %H} UTC · {where}"
        f"{g_lat:.2f}°, {g_lon:.2f}° (requested {req_lat:.3f}°, {req_lon:.3f}°)",
        x=0.01, ha="left", fontsize=12,
    )
    fig.supxlabel(ATTRIBUTION, x=0.99, ha="right", fontsize=7, color="0.4")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def list_vars(arc: Archive) -> None:
    print("surface variables:")
    for v in sorted(arc.sfc.data_vars):
        print(f"  {v:60s} {arc.sfc[v].attrs.get('units', '')}")
    print("pressure-level variables (request as <name>_<level>hPa):")
    for v in sorted(arc.pl.data_vars):
        print(f"  {v:60s} {arc.pl[v].attrs.get('units', '')}")
    print(f"  levels: {', '.join(str(int(p)) for p in arc.pl.pressure_level.values)}")
    print("derived:")
    for v, s in VARS.items():
        if s.sources or s.ptype:
            print(f"  {v:60s} from {', '.join(var_sources(v))}")
    print(f"  {'wind_speed_<level>hPa':60s} from wind_u, wind_v at that level")
    print("aliases:")
    for k, v in ALIASES.items():
        print(f"  {k:60s} = {v}")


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
    p.add_argument("--step", type=int, choices=(3, 6), default=6,
                   help="column spacing in hours (default 6); 3 is 3-hourly to 144 h, then 6-hourly")
    p.add_argument("--init", help="init time to use instead of the latest, e.g. 2026-12-15T12")
    p.add_argument("--allow-partial", action="store_true",
                   help="use the newest run even if it is still arriving (missing cells grey)")
    p.add_argument("--workers", type=int, default=64,
                   help="concurrent field downloads (default 64)")
    p.add_argument("--name", help="optional place name for the title")
    p.add_argument("--out", type=Path, help="output PNG (default: ifs_chiclet_<vars>_<site or lat_lon>_<init>.png)")
    p.add_argument("--csv", action="store_true", help="also write the plotted values to CSV")
    p.add_argument("--imperial", action="store_true",
                   help="°F, inches, mph, ft (pressure stays hPa/mb)")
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
                   help="precipitation, snowfall and runoff as running totals since init")
    p.add_argument("--slr", type=float, default=10.0,
                   help="snow-to-liquid ratio for snowfall depth (default 10, i.e. 10:1)")
    p.add_argument("--list-vars", action="store_true", help="list variables and exit")
    a = p.parse_args(argv)

    arc = Archive()
    if a.list_vars:
        list_vars(arc)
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

    lon = wrap_lon(a.lon)
    set_concurrency(a.workers)
    sources = raw_sources(a.var)
    unknown = arc.unknown(sources)
    if unknown:
        p.error(f"unknown variable(s): {', '.join(unknown)} (see --list-vars)")
    available = (arc.sfc.lead_time.values / np.timedelta64(1, "h")).astype(int)
    hours = lead_hours(a.step, a.hours, available)

    if a.init:
        init = pd.Timestamp(a.init)
    else:
        init = find_latest_run(arc, sources, a.lat, lon, int(hours[-1]), a.allow_partial)
    n_mem = arc.sfc.sizes["ensemble_member"]
    print(f"reading {len(sources) * n_mem * len(hours)} fields for run {init:%Y-%m-%d %HZ} "
          f"({len(sources)} variable(s) x {n_mem} members x {len(hours)} steps) ...")
    point = read_point(arc, sources, init, a.lat, lon, hours)

    step_txt = step_text(hours)
    specs = {
        name: display_spec(name, step_txt,
                           point[canonical(name)].attrs.get("units", "") if canonical(name) in point else "",
                           a.imperial, cm, lo, hi, a.accumulate, a.slr)
        for name, cm, lo, hi in zip(a.var, cmaps, vmins, vmaxs)
    }
    where = site_tag or f"{a.lat:.2f}_{lon:.2f}"
    out = a.out or Path(f"ifs_chiclet_{'-'.join(a.var)}_{where}_{init:%Y%m%d%H}.png")
    make_figure(point, a.var, specs, init, a.lat, lon, out, a.name, a.nlevels, a.values, a.decimals)
    print(f"wrote {out}")

    if a.csv:
        frames = []
        for name in a.var:
            df = derive(point, name, specs[name]).to_pandas().T  # rows lead, cols member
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
