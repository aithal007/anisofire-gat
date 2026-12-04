-- 02_topology_pairs.sql
-- Build consecutive-perimeter growth pairs per Incident_C.
--
-- This is the core spatio-temporal topology step:
--   * pair only consecutive snapshots (LAG/LEAD in valid time)
--   * compute growth as ST_Difference(P_{t+1}, P_t), not acreage subtraction
--   * retain dt_hours and a half-open valid_range [t0, t1)
--   * never pair across incidents
--
-- Run after 01_schema.sql and after loading nirops.perimeters.

BEGIN;

DELETE FROM nirops.growth_pairs;

INSERT INTO nirops.growth_pairs (
    incident_c,
    t0,
    t1,
    dt_hours,
    acres0,
    acres1,
    growth_acres,
    growth_geom,
    valid_range
)
WITH ordered AS (
    SELECT
        p.incident_c,
        p.valid_time,
        p.acres,
        ST_MakeValid(p.geom) AS geom,
        LEAD(p.valid_time) OVER w AS next_valid_time,
        LEAD(p.acres) OVER w AS next_acres,
        LEAD(ST_MakeValid(p.geom)) OVER w AS next_geom
    FROM nirops.perimeters p
    WINDOW w AS (PARTITION BY p.incident_c ORDER BY p.valid_time)
),
pairs AS (
    SELECT
        incident_c,
        valid_time AS t0,
        next_valid_time AS t1,
        EXTRACT(EPOCH FROM (next_valid_time - valid_time)) / 3600.0 AS dt_hours,
        acres AS acres0,
        next_acres AS acres1,
        ST_Multi(
            ST_CollectionExtract(
                ST_Difference(next_geom, geom),
                3
            )
        ) AS growth_geom
    FROM ordered
    WHERE next_valid_time IS NOT NULL
      AND next_valid_time > valid_time
)
SELECT
    incident_c,
    t0,
    t1,
    dt_hours,
    acres0,
    acres1,
    ST_Area(growth_geom::geography) / 4046.8564224 AS growth_acres,
    growth_geom,
    tstzrange(t0, t1, '[)') AS valid_range
FROM pairs
WHERE ST_IsEmpty(growth_geom) = false;

-- Empty-growth pairs are still scientifically useful (false-positive control,
-- persistence baseline), so keep a separate audit table for them.
CREATE TABLE IF NOT EXISTS nirops.zero_growth_pairs (
    incident_c text NOT NULL,
    t0 timestamptz NOT NULL,
    t1 timestamptz NOT NULL,
    dt_hours double precision NOT NULL,
    acres0 double precision,
    acres1 double precision,
    PRIMARY KEY (incident_c, t0, t1)
);

DELETE FROM nirops.zero_growth_pairs;

INSERT INTO nirops.zero_growth_pairs (incident_c, t0, t1, dt_hours, acres0, acres1)
WITH ordered AS (
    SELECT
        p.incident_c,
        p.valid_time,
        p.acres,
        LEAD(p.valid_time) OVER w AS next_valid_time,
        LEAD(p.acres) OVER w AS next_acres,
        LEAD(ST_MakeValid(p.geom)) OVER w AS next_geom,
        ST_MakeValid(p.geom) AS geom
    FROM nirops.perimeters p
    WINDOW w AS (PARTITION BY p.incident_c ORDER BY p.valid_time)
)
SELECT
    incident_c,
    valid_time,
    next_valid_time,
    EXTRACT(EPOCH FROM (next_valid_time - valid_time)) / 3600.0,
    acres,
    next_acres
FROM ordered
WHERE next_valid_time IS NOT NULL
  AND next_valid_time > valid_time
  AND ST_IsEmpty(ST_Difference(next_geom, geom));

CREATE INDEX IF NOT EXISTS zero_growth_incident_idx
    ON nirops.zero_growth_pairs (incident_c, t0);

-- Reporting view with incident metadata and growth rate.
CREATE OR REPLACE VIEW nirops.v_growth_pairs AS
SELECT
    g.pair_id,
    g.incident_c,
    i.incident_name,
    i.region,
    g.t0,
    g.t1,
    g.dt_hours,
    g.acres0,
    g.acres1,
    g.growth_acres,
    CASE WHEN g.dt_hours > 0 THEN g.growth_acres / g.dt_hours END AS growth_acres_per_hour,
    g.growth_geom,
    g.valid_range
FROM nirops.growth_pairs g
JOIN nirops.incidents i USING (incident_c);

-- Log the build.
INSERT INTO audit.ingest_log (stage, finished_at, rows_in, rows_out, status, detail)
SELECT
    '02_topology_pairs',
    now(),
    (SELECT count(*) FROM nirops.perimeters),
    (SELECT count(*) FROM nirops.growth_pairs),
    'ok',
    jsonb_build_object(
        'zero_growth_pairs', (SELECT count(*) FROM nirops.zero_growth_pairs),
        'incidents', (SELECT count(DISTINCT incident_c) FROM nirops.growth_pairs)
    );

COMMIT;
