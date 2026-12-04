"""Anderson 13 standard fuel models and FBFM13 mapping.

Values follow Anderson (1982), "Aids to determining fuel models for estimating
fire behavior", USDA FS GTR INT-122, and the fuel arrays used by GRASS r.ros.
Loads are in short tons per acre, depth in feet, SAV in ft^-1, extinction
moisture in percent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TON_PER_ACRE_TO_KG_M2 = 907.18474 / 4046.8564224  # 0.224170
FT_TO_M = 0.3048


@dataclass(frozen=True)
class FuelModel:
    code: int
    name: str
    load_1h_t_ac: float
    load_10h_t_ac: float
    load_100h_t_ac: float
    load_herb_t_ac: float
    load_wood_t_ac: float
    depth_ft: float
    sav_ft_inv: float
    mx_pct: float
    heat_content_btu_lb: float = 8000.0
    total_mineral: float = 0.0555
    effective_mineral: float = 0.01

    @property
    def total_load_t_ac(self) -> float:
        return (
            self.load_1h_t_ac
            + self.load_10h_t_ac
            + self.load_100h_t_ac
            + self.load_herb_t_ac
            + self.load_wood_t_ac
        )

    @property
    def total_load_kg_m2(self) -> float:
        return self.total_load_t_ac * TON_PER_ACRE_TO_KG_M2

    @property
    def dead_load_kg_m2(self) -> float:
        return (
            self.load_1h_t_ac + self.load_10h_t_ac + self.load_100h_t_ac
        ) * TON_PER_ACRE_TO_KG_M2

    @property
    def depth_m(self) -> float:
        return self.depth_ft * FT_TO_M

    @property
    def sav_m_inv(self) -> float:
        return self.sav_ft_inv / FT_TO_M

    @property
    def mx_frac(self) -> float:
        return self.mx_pct / 100.0

    @property
    def bulk_density_kg_m3(self) -> float:
        return self.total_load_kg_m2 / max(self.depth_m, 1e-6)


# Anderson's 13 standard fuel models.
FUEL_MODELS: dict[int, FuelModel] = {
    1: FuelModel(1, "Short grass", 0.74, 0.0, 0.0, 0.0, 0.0, 1.0, 3500, 12.0),
    2: FuelModel(2, "Timber grass and understory", 2.0, 1.0, 0.5, 0.5, 0.0, 1.0, 3000, 15.0),
    3: FuelModel(3, "Tall grass", 3.01, 0.0, 0.0, 0.0, 0.0, 2.5, 1500, 25.0),
    4: FuelModel(4, "Chaparral", 5.55, 2.6, 2.6, 0.0, 0.0, 6.0, 2000, 20.0),
    5: FuelModel(5, "Brush", 2.0, 1.0, 0.5, 1.0, 2.0, 2.0, 2000, 20.0),
    6: FuelModel(6, "Dormant brush", 1.5, 2.5, 2.0, 0.0, 0.0, 3.0, 1750, 25.0),
    7: FuelModel(7, "Southern rough", 1.13, 1.87, 1.5, 0.37, 0.0, 2.5, 1750, 40.0),
    8: FuelModel(8, "Closed timber litter", 1.5, 1.0, 2.5, 0.0, 0.0, 1.0, 2000, 30.0),
    9: FuelModel(9, "Hardwood litter", 2.92, 0.41, 0.15, 0.0, 0.0, 0.2, 2500, 25.0),
    10: FuelModel(10, "Timber litter and understory", 3.0, 2.0, 5.0, 0.0, 2.0, 1.0, 2000, 25.0),
    11: FuelModel(11, "Light logging slash", 1.5, 4.0, 5.0, 0.0, 0.0, 1.0, 1500, 15.0),
    12: FuelModel(12, "Medium logging slash", 4.0, 14.0, 16.0, 0.0, 0.0, 2.3, 1500, 20.0),
    13: FuelModel(13, "Heavy logging slash", 7.0, 23.0, 28.0, 0.0, 0.0, 3.0, 1500, 25.0),
}

FUEL_MODEL_DESCRIPTIONS = {k: v.name for k, v in FUEL_MODELS.items()}

# FBFM13 codes 1-13 are the standard models. 91-99 are non-burnable
# (urban, water, snow/ice, agriculture, barren, etc.). 0 is unknown/no data.
NONBURNABLE_CODES = set(range(91, 100))
UNKNOWN_FUEL_CODE = 0
FUEL_EMBEDDING_UNKNOWN = 0
FUEL_EMBEDDING_NONBURNABLE = 14
FUEL_EMBEDDING_SIZE = 15


def fuel_params(code: int | float | None) -> FuelModel | None:
    """Return the standard fuel model for a code, or None if unknown/non-burnable."""
    if code is None:
        return None
    try:
        c = int(code)
    except (TypeError, ValueError):
        return None
    return FUEL_MODELS.get(c)


def fuel_embedding_id(code: int | float | None) -> int:
    """Map an FBFM13 code to a stable embedding index in [0, 14]."""
    if code is None:
        return FUEL_EMBEDDING_UNKNOWN
    try:
        c = int(code)
    except (TypeError, ValueError):
        return FUEL_EMBEDDING_UNKNOWN
    if c in FUEL_MODELS:
        return c
    if c in NONBURNABLE_CODES:
        return FUEL_EMBEDDING_NONBURNABLE
    return FUEL_EMBEDDING_UNKNOWN


def is_burnable(code: int | float | None) -> bool:
    """True for standard fuel models 1-13; False for water/non-burnable/unknown."""
    return fuel_params(code) is not None


def is_nonburnable(code: int | float | None) -> bool:
    if code is None:
        return True
    try:
        c = int(code)
    except (TypeError, ValueError):
        return True
    return c in NONBURNABLE_CODES or c == UNKNOWN_FUEL_CODE


def fuel_feature_vector(code: int | float | None) -> dict[str, float]:
    """Fuel-derived numeric features for one FBFM13 code.

    Unknown/non-burnable codes get zeros, not a fabricated fuel model.
    """
    fm = fuel_params(code)
    if fm is None:
        return {
            "fuel_load_t_ac": 0.0,
            "fuel_depth_m": 0.0,
            "sav_ft_inv": 0.0,
            "mx_frac": 0.0,
            "fuel_bulk_density_kg_m3": 0.0,
            "dead_load_kg_m2": 0.0,
        }
    return {
        "fuel_load_t_ac": fm.total_load_t_ac,
        "fuel_depth_m": fm.depth_m,
        "sav_ft_inv": fm.sav_ft_inv,
        "mx_frac": fm.mx_frac,
        "fuel_bulk_density_kg_m3": fm.bulk_density_kg_m3,
        "dead_load_kg_m2": fm.dead_load_kg_m2,
    }


def wind_adjustment_factor(
    fuel_depth_m: float,
    canopy_cover_pct: float = 0.0,
    canopy_height_m: float = 0.0,
    *,
    sheltered: bool | None = None,
) -> float:
    """Midflame/10 m wind adjustment factor (Albini & Baughman 1979).

    Unsheltered: 1.83 / ln((20 + 0.36 H) / (0.13 H))
    Sheltered:   0.555 / (sqrt(cf Hc) ln((20 + 0.36 Hc)/(0.13 Hc)))
    where H and Hc are in feet, cf = (CC_fraction) * pi / 12 (Finney 1998/2004).

    If ``sheltered`` is None, sheltered conditions are assumed when canopy
    cover >= 20% and canopy height >= 2 m. Returns a value in [0, 1].
    """
    h_fuel_ft = max(float(fuel_depth_m) / FT_TO_M, 0.1)
    cc = max(0.0, min(100.0, float(canopy_cover_pct or 0.0))) / 100.0
    hc_m = max(float(canopy_height_m or 0.0), 0.0)
    hc_ft = hc_m / FT_TO_M

    if sheltered is None:
        sheltered = cc >= 0.20 and hc_m >= 2.0

    if sheltered and cc > 0.0 and hc_ft > 0.0:
        crown_fraction = min(1.0, cc * math.pi / 12.0)
        denom = math.sqrt(max(crown_fraction * hc_ft, 1e-6)) * math.log(
            (20.0 + 0.36 * hc_ft) / (0.13 * hc_ft)
        )
        waf = 0.555 / denom if denom > 0 else 0.0
    else:
        waf = 1.83 / math.log((20.0 + 0.36 * h_fuel_ft) / (0.13 * h_fuel_ft))

    return float(max(0.0, min(1.0, waf)))


def midflame_wind_ms(wind10_ms: float, waf: float) -> float:
    """Convert 10 m wind to midflame wind."""
    return float(max(0.0, wind10_ms) * max(0.0, min(1.0, waf)))


def midflame_wind_ft_min(wind10_ms: float, waf: float) -> float:
    """Convert 10 m wind (m/s) to midflame wind in ft/min (r.ros/r.spread units)."""
    return midflame_wind_ms(wind10_ms, waf) * 196.850394
