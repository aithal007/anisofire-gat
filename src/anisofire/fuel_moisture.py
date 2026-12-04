"""Dead and live fuel moisture.

Dead fuel moisture uses Simard (1968) equilibrium moisture content (EMC) with
air temperature in **degrees Fahrenheit**, then an exponential lag for the
10-h and 100-h timelag classes. This is an approximation, not a measurement.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# Timelag constants in hours.
TAU_1H = 1.0
TAU_10H = 10.0
TAU_100H = 100.0


def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def simard_emc_pct(rh_pct, temp_c) -> np.ndarray:
    """Simard (1968) equilibrium moisture content (%) for dead fuels.

    Parameters
    ----------
    rh_pct:
        Relative humidity in percent (clamped to [0, 100]).
    temp_c:
        Air temperature in degrees Celsius (converted to Fahrenheit internally).

    Returns
    -------
    numpy.ndarray
        EMC in percent, same broadcast shape as the inputs.
    """
    rh = np.clip(_as_array(rh_pct), 0.0, 100.0)
    temp_f = _as_array(temp_c) * 9.0 / 5.0 + 32.0
    out = np.full(np.broadcast(rh, temp_f).shape, np.nan, dtype=float)
    rh_b, tf_b = np.broadcast_arrays(rh, temp_f)

    low = rh_b < 10.0
    mid = (rh_b >= 10.0) & (rh_b < 50.0)
    high = rh_b >= 50.0

    out[low] = 0.03229 + 0.281073 * rh_b[low] - 0.000578 * rh_b[low] * tf_b[low]
    out[mid] = 2.22749 + 0.160107 * rh_b[mid] - 0.014784 * tf_b[mid]
    out[high] = (
        21.0606
        + 0.005565 * rh_b[high] ** 2
        - 0.00035 * rh_b[high] * tf_b[high]
        - 0.483199 * rh_b[high]
    )
    return np.clip(out, 0.0, 60.0)


def lagged_moisture(
    emc_pct: Sequence[float] | np.ndarray,
    dt_hours: Sequence[float] | np.ndarray,
    tau_hours: float,
    initial: float | None = None,
) -> np.ndarray:
    """Exponential lag of an EMC series.

    ``M_t = M_{t-1} + (EMC_t - M_{t-1}) * (1 - exp(-dt/tau))``

    NaN EMC values leave the previous moisture unchanged.
    """
    emc = _as_array(emc_pct)
    dt = np.broadcast_to(_as_array(dt_hours), emc.shape)
    if emc.size == 0:
        return emc.copy()
    out = np.empty_like(emc)
    prev = float(emc[0] if initial is None or not np.isfinite(initial) else initial)
    out[0] = prev
    for i in range(1, emc.size):
        e = emc[i]
        if not np.isfinite(e):
            out[i] = prev
            continue
        step = max(0.0, float(dt[i]))
        alpha = 1.0 - math.exp(-step / max(tau_hours, 1e-6))
        prev = prev + (e - prev) * alpha
        out[i] = prev
    return out


def dead_fuel_moistures(
    df: pd.DataFrame,
    *,
    time_col: str = "utc",
    rh_col: str = "rh_pct",
    temp_col: str = "temp_c",
    dt_col: str | None = None,
) -> pd.DataFrame:
    """Compute 1-h, 10-h, and 100-h dead fuel moisture for a fire's weather series.

    The input frame must be sorted or sortable by ``time_col``. If ``dt_col`` is
    absent, hourly differences are computed from ``time_col``.
    """
    out = df.copy()
    if time_col in out.columns:
        out[time_col] = pd.to_datetime(out[time_col], utc=True)
        out = out.sort_values(time_col).reset_index(drop=True)
    if dt_col is None:
        if time_col not in out.columns:
            raise ValueError(f"Need {time_col!r} or an explicit dt_col")
        dt = (
            out[time_col].diff().dt.total_seconds().div(3600.0).fillna(1.0).to_numpy()
        )
        dt[0] = 1.0
    else:
        dt = out[dt_col].to_numpy(dtype=float)

    emc = simard_emc_pct(out[rh_col].to_numpy(), out[temp_col].to_numpy())
    out["emc_pct"] = emc
    out["fm1_pct"] = emc
    out["fm10_pct"] = lagged_moisture(emc, dt, TAU_10H, initial=emc[0])
    out["fm100_pct"] = lagged_moisture(emc, dt, TAU_100H, initial=emc[0])
    return out


def live_moisture_pct(
    ndvi: Sequence[float] | np.ndarray | None = None,
    day_of_year: Sequence[int] | np.ndarray | None = None,
    *,
    herbaceous: bool = True,
) -> np.ndarray:
    """Live fuel moisture (%) from NDVI, or a documented seasonal prior.

    NDVI model (implementation choice, calibrated to plausible ranges):
        herb: 30 + 220 * NDVI, clipped [30, 250]
        wood: 60 +  90 * NDVI, clipped [60, 150]

    Seasonal prior (no NDVI):
        herb: 60 + 50 * sin(2*pi*(doy - 80)/365), clipped [30, 150]
        wood: 70 + 20 * sin(2*pi*(doy - 80)/365), clipped [55, 110]
    """
    if ndvi is not None:
        n = np.clip(_as_array(ndvi), 0.0, 1.0)
        if herbaceous:
            return np.clip(30.0 + 220.0 * n, 30.0, 250.0)
        return np.clip(60.0 + 90.0 * n, 60.0, 150.0)

    if day_of_year is None:
        raise ValueError("Provide ndvi or day_of_year for live moisture")
    doy = _as_array(day_of_year)
    seasonal = np.sin(2.0 * math.pi * (doy - 80.0) / 365.0)
    if herbaceous:
        return np.clip(60.0 + 50.0 * seasonal, 30.0, 150.0)
    return np.clip(70.0 + 20.0 * seasonal, 55.0, 110.0)


def moisture_scalar_summary(
    df: pd.DataFrame,
    columns: Iterable[str] = ("fm1_pct", "fm10_pct", "fm100_pct", "fm_live_pct"),
) -> dict[str, float]:
    """Median moisture values for logging/summary. Missing columns are skipped."""
    out: dict[str, float] = {}
    for col in columns:
        if col in df.columns:
            out[col] = float(pd.to_numeric(df[col], errors="coerce").median())
    return out
