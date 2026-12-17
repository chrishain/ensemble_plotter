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

# GEFS: temperature, precipitation and wind speed in imperial units
python gefs_chiclet.py --lat 41.88 --lon -87.63 \
    --var temperature_2m total_precipitation_surface wind_speed_10m --imperial

# GEFS: accumulated snowfall and ice for a winter storm
python gefs_chiclet.py --lat 44.48 --lon -73.21 \
    --var snowfall freezing_rain ice_pellets rain --accumulate --imperial --step 6

# See every variable a script can plot
python gefs_chiclet.py --list-vars
```

Each run writes a PNG named like `gefs_chiclet_<lat>_<lon>_<init>.png`. Change
it with `--out`.

## Options (both scripts)

| Option | Meaning |
|---|---|
| `--lat`, `--lon` | Point to plot. Longitude may be -180–180 or 0–360. The nearest 0.25° grid point is used, and the title shows both. |
| `--var NAME [NAME ...]` | One or more variables; each gets its own panel. |
| `--hours N` | Last lead time to plot (default: the model's full range). |
| `--init TIME` | A specific run, e.g. `2026-12-15T12`, instead of the latest. |
| `--allow-partial` | Use the newest run even if it is still arriving (missing cells are grey). |
| `--imperial` | °F, inches, mph (GEFS also: ft, miles). Pressure stays in hPa (= mb). |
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

### GEFS-only options

| Option | Meaning |
|---|---|
| `--step {3,6}` | Column spacing in hours (default 3). `6` downloads half as much data. |
| `--accumulate` | Precipitation and precipitation-type amounts as running totals since the start of the run. |
| `--slr N` | Snow-to-liquid ratio for `snowfall` depth (default 10, i.e. 10:1). |
| `--mixed {split,full}` | When several precipitation types are flagged at once: split the amount equally (default) or credit it in full to each. |
| `--workers N` | Concurrent downloads (default 64). |

## Derived variables

These are calculated from archive fields, not stored directly:

| Variable | Script | From |
|---|---|---|
| `wind_speed_10m` | both | √(u² + v²) of `wind_u_10m`, `wind_v_10m` |
| `wind_speed_100m` | AIFS | √(u² + v²) of `wind_u_100m`, `wind_v_100m` |
| `snowfall` | GEFS | snow share of precipitation × snow-to-liquid ratio (cm / in) |
| `snow_water` | GEFS | snow share of precipitation, liquid equivalent |
| `rain` | GEFS | rain share of precipitation |
| `freezing_rain` | GEFS | freezing-rain share, liquid equivalent |
| `ice_pellets` | GEFS | ice-pellet share, liquid equivalent |

**How precipitation types work (GEFS):** each step's precipitation goes to the
type(s) GEFS flags (`categorical_*_surface`) at the end of that step. With
`--mixed split`, steps with several flags are divided equally, so the types
always add up to total precipitation.

Limitations:
- A changeover in the middle of a step all goes to the later type.
- Snowfall uses a fixed ratio rather than a temperature-dependent one, because
  the dataset has no temperatures above the surface.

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

AIFS is stored for fast point reads and needs only about 12 MB per variable.

**Latest run.** The newest run is often still being published. Both scripts
fall back to the most recent complete run and print a note when they do.

**First step.** Fields averaged or accumulated over the previous step, such as
precipitation and radiation, have no value at lead 0. That column is grey.

**Quirks (GEFS).** Values dynamical.org documents as unusable are blanked:
- cloud ceiling above 19,000 m
- frozen-precipitation % below -0.1
- helicity beyond ±2,000 m² s⁻²

## Data credits

- ECMWF AIFS ENS forecast data processed by dynamical.org from ECMWF Open Data
  (CC BY 4.0 and ECMWF Terms of Use).
- NOAA NWS NCEP GEFS data processed by dynamical.org from NOAA Open Data
  Dissemination archives (CC BY 4.0).

Each plot carries its dataset's credit line in the footer.
