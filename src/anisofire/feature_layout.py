"""Single source of truth for feature order.

These lists must stay in sync with ``configs/default.yaml``. Keeping the names
and indices in one place prevents silent column-order bugs between the dataset
builder, the physics bias, ablations, and the evaluation code.
"""

from __future__ import annotations

# Static node features, in the order produced by features.build_node_static().
FEATURE_STATIC = [
    "elev_m",
    "slope_deg",
    "aspect_sin",
    "aspect_cos",
    "canopy_cover_frac",
    "canopy_height_m",
    "crown_base_height_m",
    "crown_bulk_density",
    "fuel_load_t_ac",
    "fuel_depth_m",
    "sav_ft_inv",
    "mx_frac",
    "is_nonburnable",
    "is_water",
    "cell_area_ha",
    "elev_std_m",
    "ndvi",
    "nbr",
    "s2_valid",
]

# Per-snapshot node features, in the order produced by
# features.build_dynamic_sequence().
FEATURE_DYNAMIC = [
    "burned_t",
    "dist_to_front_m",
    "dist_norm",
    "wind_speed_ms",
    "wind_from_sin",
    "wind_from_cos",
    "wind_align",
    "upslope_align",
    "erc",
    "bi",
    "fm1_pct",
    "fm10_pct",
    "fm100_pct",
    "fm_live_pct",
    "ros_base_m_min",
    "ros_max_m_min",
    "ros_proj_m_min",
    "vpd_kpa",
    "fm1000_pct",
    "wind_steadiness",
    "wind_max_ms",
    "history_valid",
]

# Directed edge features, in the order produced by h3_graph.edge_features().
FEATURE_EDGE = [
    "dist_km",
    "bearing_sin",
    "bearing_cos",
    "wind_align",
    "crosswind",
    "upslope_align",
    "rel_elev_m",
    "slope_diff_deg",
    "barrier",
    "ring2",
    "ros_ratio",
]

STATIC_INDEX = {name: i for i, name in enumerate(FEATURE_STATIC)}
DYNAMIC_INDEX = {name: i for i, name in enumerate(FEATURE_DYNAMIC)}
EDGE_INDEX = {name: i for i, name in enumerate(FEATURE_EDGE)}

# Binary / bounded channels that must not be z-scored.
STATIC_PASSTHROUGH = ("is_nonburnable", "is_water", "s2_valid")
DYNAMIC_PASSTHROUGH = ("burned_t", "history_valid")
EDGE_PASSTHROUGH = ("barrier", "ring2")

WIND_DYNAMIC = (
    "wind_speed_ms",
    "wind_from_sin",
    "wind_from_cos",
    "wind_align",
    "wind_steadiness",
    "wind_max_ms",
)
WIND_EDGE = ("wind_align", "crosswind")
SLOPE_STATIC = ("slope_deg", "aspect_sin", "aspect_cos")
SLOPE_DYNAMIC = ("upslope_align",)
SLOPE_EDGE = ("upslope_align", "rel_elev_m", "slope_diff_deg")
ROS_DYNAMIC = ("ros_base_m_min", "ros_max_m_min", "ros_proj_m_min")
ROS_EDGE = ("ros_ratio",)

# Five terms consumed by the fixed physics attention bias, in this order:
# [wind_align, crosswind, upslope_align, barrier, ring2].
EDGE_PHYSICS_NAMES = ("wind_align", "crosswind", "upslope_align", "barrier", "ring2")
EDGE_PHYSICS_INDEX = {name: i for i, name in enumerate(EDGE_PHYSICS_NAMES)}


def indices(feature_names, names) -> list[int]:
    """Return indices of ``names`` inside ``feature_names``, ignoring absent names."""
    lookup = {name: i for i, name in enumerate(feature_names)}
    return [lookup[n] for n in names if n in lookup]
