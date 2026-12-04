-- 03_aoi_export.sql
-- AOI helpers for GEE exports and GRASS case grids.
--
-- All buffers are computed in EPSG:5070 (CONUS Albers, metres) and returned in
-- EPSG:4326 for GEE. The grid origin is snapped to the export resolution so
-- repeat exports align exactly.

BEGIN;

-- Buffered AOI for one incident. Returns a MultiPolygon and its WGS84 bbox.
CREATE OR REPLACE FUNCTION nirops.aoi(
    p_incident_c text,
    p_buffer_m double precision DEFAULT 5000.0
)
RETURNS TABLE (
    incident_c text,
    buffer_m double precision,
    geom_4326 geometry(MultiPolygon, 4326),
    xmin double precision,
    ymin double precision,
    xmax double precision,
    ymax double precision
)
LANGUAGE sql
STABLE
AS $$
    WITH u AS (
        SELECT
            p_incident_c AS incident_c,
            ST_Transform(
                ST_Union(ST_MakeValid(p.geom)),
                5070
            ) AS geom_5070
        FROM nirops.perimeters p
        WHERE p.incident_c = p_incident_c
        GROUP BY p.incident_c
    ),
    b AS (
        SELECT
            u.incident_c,
            p_buffer_m AS buffer_m,
            ST_Multi(ST_Buffer(u.geom_5070, p_buffer_m)) AS geom_5070
        FROM u
    )
    SELECT
        b.incident_c,
        b.buffer_m,
        ST_Transform(b.geom_5070, 4326)::geometry(MultiPolygon, 4326),
        ST_XMin(Box3D(b.geom_5070)),
        ST_YMin(Box3D(b.geom_5070)),
        ST_XMax(Box3D(b.geom_5070)),
        ST_YMax(Box3D(b.geom_5070))
    FROM b;
$$;

COMMENT ON FUNCTION nirops.aoi(text, double precision) IS
    'Buffered incident AOI in EPSG:4326 plus a metric EPSG:5070 bbox for export grids';

-- Export queue: one row per incident with year/region and a deterministic name.
CREATE OR REPLACE VIEW nirops.v_export_queue AS
SELECT
    i.incident_c,
    i.incident_name,
    i.region,
    i.year_first,
    i.year_last,
    i.snapshot_count,
    i.max_acres,
    i.centroid,
    -- 5 km buffer default; GEE script may override.
    (nirops.aoi(i.incident_c, 5000)).geom_4326 AS aoi_geom,
    (nirops.aoi(i.incident_c, 5000)).xmin AS xmin_5070,
    (nirops.aoi(i.incident_c, 5000)).ymin AS ymin_5070,
    (nirops.aoi(i.incident_c, 5000)).xmax AS xmax_5070,
    (nirops.aoi(i.incident_c, 5000)).ymax AS ymax_5070
FROM nirops.incidents i
WHERE i.snapshot_count >= 2;

-- H3 cells intersecting a buffered AOI. Useful for pre-seeding features.h3_cells
-- from Python/SQL; the Python builder remains authoritative for active domains.
CREATE OR REPLACE FUNCTION features.h3_cells_in_aoi(
    p_incident_c text,
    p_buffer_m double precision DEFAULT 5000.0
)
RETURNS TABLE (h3 text)
LANGUAGE sql
STABLE
AS $$
    SELECT c.h3
    FROM features.h3_cells c
    JOIN nirops.aoi(p_incident_c, p_buffer_m) a
      ON ST_Intersects(c.geom, ST_Transform(a.geom_4326, 5070));
$$;

-- Convenience: growth pairs for one incident with a metric growth area.
CREATE OR REPLACE VIEW nirops.v_growth_pairs_metric AS
SELECT
    g.*,
    ST_Area(g.growth_geom::geography) AS growth_m2
FROM nirops.growth_pairs g;

COMMIT;
