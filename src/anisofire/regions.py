"""USFS administrative region assignment for NIROPS incidents.

The NIROPS 2020–2024 release covers USFS Regions 1–6 but ships **no region
column** (fields: ``Incident_C, UTC, DateUTC, Acres, IRWINID, Inc Name,
Inc Number``). ``Incident_C`` starts with the two-letter state of the
dispatching unit (e.g. ``CA-AEU-017769_Electra``), which we map to a USFS
region. Idaho and Wyoming are split between regions, so they use location:

* Idaho north of ~45.5° N (Idaho Panhandle, Nez Perce–Clearwater) → R1,
  otherwise → R4 (Salmon–Challis, Boise, Sawtooth, Payette, Caribou–Targhee).
* Wyoming west of ~109.8° W (Bridger–Teton, Caribou–Targhee) → R4, otherwise R2.

This is an approximation of the official boundaries, good enough for a
region-blocked spatial holdout; it is documented in ``docs/VERIFICATION.md``.
"""

from __future__ import annotations

import math

STATE_REGION = {
    "MT": 1, "ND": 1,
    "CO": 2, "SD": 2, "NE": 2, "KS": 2,
    "AZ": 3, "NM": 3, "OK": 3, "TX": 3,
    "UT": 4, "NV": 4,
    "CA": 5, "HI": 5,
    "OR": 6, "WA": 6,
}


def _coarse_region(lon: float, lat: float) -> int:
    """Location-only fallback for unknown prefixes (rare)."""
    if lon < -116.5 and lat >= 42.0:
        return 6
    if lon < -114.0 and lat < 42.0:
        return 5 if lon < -119.5 or lat < 38.5 and lon < -117.0 else 4
    if lat < 37.0:
        return 3
    if lat >= 45.5 and lon < -104.0:
        return 1
    if lon < -109.8:
        return 4
    return 2


def usfs_region(incident_c: str, lon: float | None = None, lat: float | None = None) -> int | None:
    """Return the USFS region (1–6) for an incident, or ``None`` if unknown."""
    state = str(incident_c or "").strip()[:2].upper()
    has_xy = lon is not None and lat is not None and math.isfinite(lon) and math.isfinite(lat)
    if state == "ID":
        if not has_xy:
            return 4
        return 1 if lat >= 45.5 else 4
    if state == "WY":
        if not has_xy:
            return 2
        return 4 if lon < -109.8 else 2
    if state in STATE_REGION:
        return STATE_REGION[state]
    if has_xy:
        return _coarse_region(float(lon), float(lat))
    return None
