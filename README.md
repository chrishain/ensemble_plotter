# ensemble_plotter

Chiclet plots of ensemble weather forecasts at a single point, built from
[dynamical.org](https://dynamical.org)'s open forecast archives.

A chiclet plot is a grid of coloured cells. There is one row per ensemble member
(control at the top) and an **ensemble-mean row** at the bottom. There is one
column per forecast step, so you can see at a glance how much the members agree
over time. Each script uses the most recent complete model run automatically.

| Script | Model | Members | Steps | Range |
|---|---|---|---|---|
| `aifs_chiclet.py` | ECMWF AIFS ENS ([catalog](https://dynamical.org/catalog/ecmwf-aifs-ens-forecast/)) | 51 | 6-hourly | 0–360 h (15 days) |
| `gefs_chiclet.py` | NOAA GEFS 0.25° ([catalog](https://dynamical.org/catalog/noaa-gefs-forecast-10-day-0-25-degree-virtual/)) | 31 | 3-hourly | 0–240 h (10 days) |
| `ifs_chiclet.py` | ECMWF IFS ENS 0.25° ([catalog](https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree-virtual/)) | 51 | 6-hourly (or 3-hourly to 144 h) | 0–360 h (15 days), 00/12 UTC runs |

## Install

Python 3.12+ with `dynamical-catalog` (it brings in icechunk, xarray and zarr)
and matplotlib:

```bash
pip install --only-binary=:all: "dynamical-catalog>=1" matplotlib pandas
```

`--only-binary=:all:` avoids a slow source build of a Rust dependency on some
machines. No credentials are needed: all data is public on AWS Open Data.

## Quick start

```bash
# AIFS: 2 m temperature at Oklahoma City, newest run, full 15 days
python aifs_chiclet.py --lat 35.47 --lon -97.52 --var temperature_2m --name "Oklahoma City"

# Any script: use an ASOS station ID instead of --lat/--lon
python gefs_chiclet.py --site KHSV --var temperature_2m total_precipitation_surface --imperial

# GEFS: temperature, precipitation and wind speed in imperial units
python gefs_chiclet.py --lat 41.88 --lon -87.63 \
    --var temperature_2m total_precipitation_surface wind_speed_10m --imperial

# GEFS: accumulated snowfall and ice for a winter storm
python gefs_chiclet.py --lat 44.48 --lon -73.21 \
    --var snowfall freezing_rain ice_pellets rain --accumulate --imperial --step 6

# IFS: surface and pressure-level variables together
python ifs_chiclet.py --lat 51.51 --lon -0.13 --name London \
    --var temperature_2m total_precipitation temperature_850hPa geopotential_height_500hPa

# See every variable a script can plot
python gefs_chiclet.py --list-vars
```

Each run writes a PNG named like `gefs_chiclet_<vars>_<lat>_<lon>_<init>.png`, or `gefs_chiclet_<vars>_<site>_<init>.png` with `--site` (several `--var` names are joined with `-`). Change
it with `--out`.

## Options (all scripts)

| Option | Meaning |
|---|---|
| `--lat`, `--lon` | Point to plot. Longitude may be -180–180 or 0–360. The nearest 0.25° grid point is used, and the title shows both. |
| `--site ID` | An ASOS/ICAO station ID such as `KHSV`, instead of `--lat`/`--lon`. Its coordinates come from `us_stations.csv` (about 2,200 US sites). Case doesn't matter, and a 3-letter ID such as `HSV` finds `KHSV` (or `P…` in Alaska/Hawaii). The station name goes in the title unless you give `--name`. |
| `--stations FILE` | Use a different station CSV for `--site` (columns `ICAO`, `NAME`, `STATE`, `LAT`, `LON`). |
| `--var NAME [NAME ...]` | One or more variables; each gets its own panel. |
| `--hours N` | Last lead time to plot (default: the model's full range). |
| `--init TIME` | A specific run, e.g. `2026-12-15T12`, instead of the latest. |
| `--allow-partial` | Use the newest run even if it is still arriving (missing cells are grey). |
| `--imperial` | °F, inches, mph (GEFS/IFS also: ft; GEFS also: miles). Pressure stays in hPa (= mb). |
| `--cmap NAME [...]` | Any matplotlib colormap (`turbo`, `viridis`, `RdBu_r`, ...). |
| `--vmin V [...]`, `--vmax V [...]` | Colour-scale range in the displayed units. |
| `--nlevels N` | Number of colour bins (default 12). |
| `--values [all\|mean]` | Print each chiclet's number inside its box. `all` (the default when the flag is given bare) labels every cell and enlarges the figure so the numbers fit; `mean` labels only the ensemble-mean row and keeps the normal size. Text is black or white to suit the cell colour; zeros are left blank for variables whose scale starts at zero (precipitation, snow, CAPE …) so dry periods stay clean. |
| `--decimals N` | Decimal places for `--values` (default: automatic — 0 for values ≳20, 1 for ≳1, else 2). |
| `--name TEXT` | Place name for the title. |
| `--csv` | Also write the plotted values (every member and the mean) to CSV. |
| `--out FILE` | Output PNG path. |

`--cmap`, `--vmin` and `--vmax` take either one value for all panels or one per
`--var`, in the same order. Use `auto` to leave a bound automatic:

```bash
python gefs_chiclet.py --lat 40 --lon -105 --var temperature_2m total_precipitation_surface \
    --cmap turbo Blues --vmin -10 auto --vmax 30 auto
```

If you don't set a range, precipitation and snow use fixed rain-style bins and
everything else is scaled to the data. A range you set replaces the fixed bins.

### GEFS and IFS options

| Option | Script | Meaning |
|---|---|---|
| `--step {3,6}` | GEFS, IFS | Column spacing in hours. GEFS default 3; `6` downloads half as much data. IFS default 6; `3` is 3-hourly to 144 h and 6-hourly after, so columns widen at 144 h. |
| `--accumulate` | GEFS, IFS | Precipitation and precipitation-type amounts as running totals since the start of the run (IFS also: snowfall water equivalent, runoff). |
| `--slr N` | GEFS, IFS | Snow-to-liquid ratio for `snowfall` depth (default 10, i.e. 10:1). |
| `--mixed {split,full}` | GEFS | When several precipitation types are flagged at once: split the amount equally (default) or credit it in full to each. |
| `--workers N` | GEFS, IFS | Concurrent downloads (default 64). |

### IFS pressure levels

Request a pressure-level variable as `<name>_<level>hPa`, e.g.
`temperature_850hPa`, `geopotential_height_500hPa` (shown in dam),
`relative_humidity_700hPa`, `wind_speed_250hPa` (derived from U and V).
`--list-vars` shows the names and levels available. `total_precipitation` and
`convective_precipitation` are short aliases for the IFS run-total names.

## Derived variables

These are calculated from archive fields, not stored directly:

| Variable | Script | From |
|---|---|---|
| `wind_speed_10m` | all | √(u² + v²) of `wind_u_10m`, `wind_v_10m` |
| `wind_speed_100m` | AIFS, IFS | √(u² + v²) of `wind_u_100m`, `wind_v_100m` |
| `wind_speed_<level>hPa` | IFS | √(u² + v²) at that pressure level |
| `relative_humidity_2m` | IFS | 2 m temperature and dew point (Magnus formula) |
| `snowfall` | GEFS, IFS | snow amount × snow-to-liquid ratio (cm / in) |
| `snow_water` | GEFS, IFS | snow amount, liquid equivalent |
| `rain` | GEFS, IFS | rain amount |
| `freezing_rain` | GEFS, IFS | freezing-rain amount, liquid equivalent |
| `ice_pellets` | GEFS, IFS | ice-pellet amount, liquid equivalent |

**How precipitation types work (GEFS):** each step's precipitation goes to the
type(s) GEFS flags (`categorical_*_surface`) at the end of that step. With
`--mixed split`, steps with several flags are divided equally, so the types
always add up to total precipitation.

**How precipitation types work (IFS):** snow is ECMWF's own snowfall water
equivalent (`snowfall_water_equivalent_run_total_surface`). The liquid rest
(total minus snowfall) goes to freezing rain if the precipitation-type code
(`categorical_precipitation_type_surface`) at the end of the step is freezing
rain or freezing drizzle, to ice pellets if it is ice pellets, and otherwise to
rain. The types always add up to total precipitation.

Limitations:
- A changeover in the middle of a step all goes to the later type (for IFS,
  only the split of the liquid part depends on this).
- Snowfall uses a fixed ratio rather than a temperature-dependent one.
- IFS snowfall exists only for runs from 2025-11-20 12 UTC onwards, so the IFS
  precipitation types are blank (grey) for older runs.

## Things to know

**Precipitation and averaged fields (GEFS).** GEFS stores precipitation,
radiation, heat fluxes and cloud cover in 6-hour buckets:
- at 3, 9, 15… h a value covers the last 3 h;
- at 6, 12, 18… h it covers the last 6 h.

At `--step 3` the script splits these into plain 3-hour amounts. At `--step 6`
each column is already a 6-hour value. Max/min temperature show the extreme over
the last 3 or 6 hours.

**Download size (GEFS).** This archive stores each forecast step as a whole
global map, so a point series needs one map per member per step: about 2,500
maps (roughly 1–2 GB) per variable at 3-hourly steps. The script downloads them
in parallel and prints the time taken. To reduce the download, use `--step 6`,
a shorter `--hours`, or `--mixed full` for single precipitation types.

**Download size (IFS).** Same map-per-step layout as GEFS: about 3,100 maps
per variable at `--step 6` (about 4,300 at `--step 3`). Expect a few minutes and
a few GB per variable; `--hours` cuts it. Derived precipitation types read three
fields (total, snowfall, type code) except `snowfall`/`snow_water`, which read one.

AIFS is stored for fast point reads and needs only about 12 MB per variable.

**Latest run.** The newest run is often still being published. All scripts
fall back to the most recent complete run and print a note when they do.

**First step.** Fields averaged or accumulated over the previous step, such as
precipitation and radiation, have no value at lead 0. That column is grey.

**Run totals (IFS).** IFS stores precipitation, snowfall, runoff, radiation and
surface stress as totals since the start of the run. The script plots the
amount over each step (radiation and stress as the mean over the step, in
W m⁻² and N m⁻²), or the running total with `--accumulate`.

**Variable coverage (IFS).** Some IFS fields exist only for part of the
archive, matching what ECMWF published; earlier runs are blank. For example,
`convective_available_potential_energy_surface` stops at 2024-11-12 (use
`most_unstable_convective_available_potential_energy_surface`), and
low/medium/high cloud cover and convective precipitation start 2026-10-20.
dynamical.org's validation report has the full list.

**Quirks (GEFS).** Values dynamical.org documents as unusable are blanked:
- cloud ceiling above 19,000 m
- frozen-precipitation % below -0.1
- helicity beyond ±2,000 m² s⁻²

## Data credits

- ECMWF AIFS ENS forecast data processed by dynamical.org from ECMWF Open Data
  (CC BY 4.0 and ECMWF Terms of Use).
- NOAA NWS NCEP GEFS data processed by dynamical.org from NOAA Open Data
  Dissemination archives (CC BY 4.0).
- ECMWF IFS ENS forecast data processed by dynamical.org from ECMWF Open Data
  (CC BY 4.0 and ECMWF Terms of Use).

Each plot carries its dataset's credit line in the footer.
