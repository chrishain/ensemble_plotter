"""Look up ASOS station coordinates by ICAO ID from us_stations.csv.

The CSV (columns ICAO, NAME, STATE, LAT, LON, ...) sits next to the chiclet
scripts. Used by their --site option.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent / "us_stations.csv"


@dataclass
class Station:
    icao: str
    name: str
    state: str
    lat: float
    lon: float

    @property
    def label(self) -> str:
        """Title text, e.g. 'KHSV – Huntsville Intl/C.T.Jones Field Airport, AL'."""
        place = self.name.title()
        if self.state:
            place += f", {self.state}"
        return f"{self.icao} – {place}"


def load(path: Path = DEFAULT_CSV) -> dict[str, Station]:
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["ICAO"].strip().upper(): Station(
                row["ICAO"].strip().upper(), row["NAME"].strip(), (row.get("STATE") or "").strip(),
                float(row["LAT"]), float(row["LON"]),
            )
            for row in csv.DictReader(f)
        }


def lookup(site: str, path: Path = DEFAULT_CSV) -> Station:
    """Find a station by ICAO ID (case-insensitive). 'HSV' also finds 'KHSV'.

    Raises LookupError with close matches when the ID is not in the file.
    """
    if not path.exists():
        raise LookupError(f"station file not found: {path}")
    table = load(path)
    key = site.strip().upper()
    for k in (key, "K" + key, "P" + key):  # 3-letter IDs: K (lower 48) or P (AK/HI)
        if k in table:
            return table[k]
    import difflib

    close = difflib.get_close_matches(key, table, n=5, cutoff=0.6)
    hint = f" (did you mean {', '.join(close)}?)" if close else ""
    raise LookupError(f"site {site!r} not in {path.name}{hint}")
