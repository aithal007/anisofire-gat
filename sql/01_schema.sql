-- 01_schema.sql
-- AnisoFire-GAT PostGIS schema: bitemporal perimeters, growth pairs, H3 outputs.
-- Run as a user with CREATE EXTENSION privileges.
--
-- Conventions:
--   valid_time       = UTC time the perimeter was true (NIROPS UTC field)
--   transaction_time = when the row entered this database (ingestion/version)
--   geometry         = EPSG:4326 (WGS84) for perimeters; EPSG:5070 for H3 cells
--
-- The h3-pg extension is optional. H3 indexes are stored as text so the schema
-- works on a stock PostGIS install; geometry is generated in Python.

BEGIN;

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE SCHEMA IF NOT EXISTS nirops;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS audit;

COMMENT ON SCHEMA nirops IS 'NIROPS airborne IR perimeter archive and derived growth pairs';
COMMENT ON SCHEMA features IS 'H3 tessellation, graph edges, model predictions';
COMMENT ON SCHEMA audit IS 'Ingestion, validation, and leakage audit records';

-- ---------------------------------------------------------------------------
-- Incidents
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS nirops.incidents (
    incident_c      text PRIMARY KEY,
    incident_name   text,
    inc_number      text,
    irwin_id        text,
    region          integer,
    year_first      integer,
    year_last       integer,
    snapshot_count  integer,
    max_acres       double precision,
    centroid        geometry(Point, 4326),
    geom_union      geometry(MultiPolygon, 4326),
    source          text,
    ingested_at     timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS incidents_region_idx
    ON nirops.incidents (region);

CREATE INDEX IF NOT EXISTS incidents_geom_union_gix
    ON nirops.incidents USING GIST (geom_union);

COMMENT ON COLUMN nirops.incidents.incident_c IS
    'NIROPS Incident_C: the grouping key for splits, joins, and leakage checks';

-- ---------------------------------------------------------------------------
-- Perimeters (bitemporal facts)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS nirops.perimeters (
    perimeter_id     bigserial PRIMARY KEY,
    incident_c       text NOT NULL REFERENCES nirops.incidents (incident_c)
                     ON UPDATE CASCADE ON DELETE CASCADE,
    valid_time       timestamptz NOT NULL,
    transaction_time timestamptz NOT NULL DEFAULT now(),
    acres            double precision,
    geom             geometry(MultiPolygon, 4326) NOT NULL,
    source_file      text,
    source_hash      text,
    ingested_at      timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT perimeters_geom_srid CHECK (ST_SRID(geom) = 4326),
    CONSTRAINT perimeters_acres_nonnegative CHECK (acres IS NULL OR acres >= 0)
);

CREATE UNIQUE INDEX IF NOT EXISTS perimeters_incident_valid_hash_uidx
    ON nirops.perimeters (incident_c, valid_time, source_hash);

CREATE INDEX IF NOT EXISTS perimeters_incident_valid_idx
    ON nirops.perimeters (incident_c, valid_time);

CREATE INDEX IF NOT EXISTS perimeters_valid_brin
    ON nirops.perimeters USING BRIN (valid_time);

CREATE INDEX IF NOT EXISTS perimeters_geom_gix
    ON nirops.perimeters USING GIST (geom);

COMMENT ON COLUMN nirops.perimeters.valid_time IS
    'Observation time (NIROPS UTC), not ingestion time';
COMMENT ON COLUMN nirops.perimeters.transaction_time IS
    'Time this version was recorded in the database';
COMMENT ON COLUMN nirops.perimeters.geom IS
    'MultiPolygon EPSG:4326; repaired with ST_MakeValid before insert';

-- Bitemporal view: shows both clocks plus the union geometry.
CREATE OR REPLACE VIEW nirops.v_perimeters_bitemporal AS
SELECT
    p.perimeter_id,
    p.incident_c,
    i.incident_name,
    p.valid_time,
    p.transaction_time,
    p.acres,
    p.geom,
    p.source_file,
    p.source_hash
FROM nirops.perimeters p
JOIN nirops.incidents i USING (incident_c);

-- Consecutive-perimeter intervals in valid time. This is the physical
-- "this perimeter was the latest known state until the next collection" view.
CREATE OR REPLACE VIEW nirops.v_snapshot_intervals AS
SELECT
    incident_c,
    valid_time AS valid_from,
    LEAD(valid_time) OVER (PARTITION BY incident_c ORDER BY valid_time) AS valid_to,
    tstzrange(
        valid_time,
        LEAD(valid_time) OVER (PARTITION BY incident_c ORDER BY valid_time),
        '[)'
    ) AS valid_range,
    acres,
    geom
FROM nirops.perimeters;

-- ---------------------------------------------------------------------------
-- Growth pairs (populated by 02_topology_pairs.sql)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS nirops.growth_pairs (
    pair_id          bigserial PRIMARY KEY,
    incident_c       text NOT NULL REFERENCES nirops.incidents (incident_c)
                     ON UPDATE CASCADE ON DELETE CASCADE,
    t0               timestamptz NOT NULL,
    t1               timestamptz NOT NULL,
    dt_hours         double precision NOT NULL,
    acres0           double precision,
    acres1           double precision,
    growth_acres     double precision,
    growth_geom      geometry(MultiPolygon, 4326),
    valid_range      tstzrange,
    txn_time         timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT growth_pairs_order CHECK (t1 > t0),
    CONSTRAINT growth_pairs_dt_positive CHECK (dt_hours > 0)
);

CREATE INDEX IF NOT EXISTS growth_pairs_incident_t0_idx
    ON nirops.growth_pairs (incident_c, t0);

CREATE INDEX IF NOT EXISTS growth_pairs_growth_geom_gix
    ON nirops.growth_pairs USING GIST (growth_geom);

-- ---------------------------------------------------------------------------
-- H3 tessellation and graph outputs
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS features.h3_cells (
    h3          text PRIMARY KEY,
    resolution  smallint NOT NULL CHECK (resolution BETWEEN 0 AND 15),
    geom        geometry(Polygon, 5070) NOT NULL,
    centroid    geometry(Point, 5070) NOT NULL,
    area_m2     double precision,
    CONSTRAINT h3_cells_srid CHECK (ST_SRID(geom) = 5070)
);

CREATE INDEX IF NOT EXISTS h3_cells_geom_gix
    ON features.h3_cells USING GIST (geom);

CREATE INDEX IF NOT EXISTS h3_cells_centroid_gix
    ON features.h3_cells USING GIST (centroid);

CREATE TABLE IF NOT EXISTS features.h3_edges (
    src_h3       text NOT NULL REFERENCES features.h3_cells (h3) ON DELETE CASCADE,
    dst_h3       text NOT NULL REFERENCES features.h3_cells (h3) ON DELETE CASCADE,
    distance_m   double precision NOT NULL,
    bearing_deg  double precision NOT NULL,
    ring         smallint NOT NULL DEFAULT 1,
    barrier      boolean NOT NULL DEFAULT false,
    PRIMARY KEY (src_h3, dst_h3),
    CONSTRAINT h3_edges_no_self_loop CHECK (src_h3 <> dst_h3)
);

CREATE INDEX IF NOT EXISTS h3_edges_dst_idx
    ON features.h3_edges (dst_h3);

CREATE TABLE IF NOT EXISTS features.h3_snapshots (
    incident_c      text NOT NULL REFERENCES nirops.incidents (incident_c)
                    ON DELETE CASCADE,
    valid_time      timestamptz NOT NULL,
    h3              text NOT NULL REFERENCES features.h3_cells (h3) ON DELETE CASCADE,
    burned          boolean,
    burn_fraction   double precision,
    prob            double precision,
    pred            boolean,
    observed        boolean,
    residual        double precision,
    dist_to_front_m double precision,
    fuel_model      smallint,
    split           text,
    model_name      text,
    PRIMARY KEY (incident_c, valid_time, h3)
);

CREATE INDEX IF NOT EXISTS h3_snapshots_time_idx
    ON features.h3_snapshots (valid_time);

CREATE INDEX IF NOT EXISTS h3_snapshots_incident_idx
    ON features.h3_snapshots (incident_c, valid_time);

-- Fire-level split manifest. The split script writes one row per incident.
CREATE TABLE IF NOT EXISTS features.fire_splits (
    incident_c   text PRIMARY KEY REFERENCES nirops.incidents (incident_c)
                 ON DELETE CASCADE,
    split        text NOT NULL CHECK (split IN ('train', 'val', 'test')),
    protocol     text NOT NULL CHECK (protocol IN ('temporal', 'spatial', 'combined')),
    fold_year    integer,
    region       integer,
    assigned_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS fire_splits_split_idx
    ON features.fire_splits (split);

-- ---------------------------------------------------------------------------
-- Audit
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS audit.ingest_log (
    run_id        bigserial PRIMARY KEY,
    stage         text NOT NULL,
    started_at    timestamptz NOT NULL DEFAULT now(),
    finished_at   timestamptz,
    rows_in       bigint,
    rows_out      bigint,
    status        text NOT NULL DEFAULT 'running'
                  CHECK (status IN ('running', 'ok', 'warning', 'failed')),
    detail        jsonb
);

CREATE TABLE IF NOT EXISTS audit.validation_results (
    check_id      bigserial PRIMARY KEY,
    checked_at    timestamptz NOT NULL DEFAULT now(),
    check_name    text NOT NULL,
    severity      text NOT NULL CHECK (severity IN ('hard', 'soft')),
    violations    bigint NOT NULL,
    detail        text
);

COMMIT;
