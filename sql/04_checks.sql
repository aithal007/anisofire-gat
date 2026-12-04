-- 04_checks.sql
-- Integrity and leakage checks. Returns one row per check with a severity.
-- Hard violations should be zero before training/evaluation.
--
-- Usage:
--   psql "$ANISOFIRE_DSN" -f sql/04_checks.sql
--   psql "$ANISOFIRE_DSN" -c "SELECT * FROM audit.v_latest_checks;"

BEGIN;

CREATE OR REPLACE VIEW audit.v_latest_checks AS
WITH checks AS (

    -- 1. Duplicate perimeters: same incident + valid_time + source hash.
    SELECT
        'duplicate_perimeters'::text AS check_name,
        'hard'::text AS severity,
        count(*)::bigint AS violations,
        'Duplicate (incident_c, valid_time, source_hash) rows'::text AS detail
    FROM (
        SELECT incident_c, valid_time, source_hash, count(*) AS n
        FROM nirops.perimeters
        GROUP BY incident_c, valid_time, source_hash
        HAVING count(*) > 1
    ) d

    UNION ALL

    -- 2. Invalid geometries.
    SELECT
        'invalid_perimeter_geometry',
        'hard',
        count(*),
        'ST_IsValid(geom) = false; repair with ST_MakeValid'
    FROM nirops.perimeters
    WHERE ST_IsValid(geom) = false

    UNION ALL

    -- 3. Wrong SRID.
    SELECT
        'perimeter_srid_mismatch',
        'hard',
        count(*),
        'Perimeters must be EPSG:4326'
    FROM nirops.perimeters
    WHERE ST_SRID(geom) <> 4326

    UNION ALL

    -- 4. Transactions recorded before the observation.
    SELECT
        'transaction_before_valid',
        'hard',
        count(*),
        'transaction_time < valid_time (clock or ingestion bug)'
    FROM nirops.perimeters
    WHERE transaction_time < valid_time

    UNION ALL

    -- 5. Growth pairs out of order.
    SELECT
        'growth_pair_order',
        'hard',
        count(*),
        'growth_pairs.t1 <= t0'
    FROM nirops.growth_pairs
    WHERE t1 <= t0

    UNION ALL

    -- 6. H3 edge self-loops.
    SELECT
        'h3_edge_self_loop',
        'hard',
        count(*),
        'src_h3 = dst_h3'
    FROM features.h3_edges
    WHERE src_h3 = dst_h3

    UNION ALL

    -- 7. H3 snapshot pointing at a missing cell.
    SELECT
        'h3_snapshot_orphan',
        'hard',
        count(*),
        'h3_snapshots.h3 not present in h3_cells'
    FROM features.h3_snapshots s
    LEFT JOIN features.h3_cells c USING (h3)
    WHERE c.h3 IS NULL

    UNION ALL

    -- 8. H3 cell SRID.
    SELECT
        'h3_cell_srid_mismatch',
        'hard',
        count(*),
        'h3_cells.geom must be EPSG:5070'
    FROM features.h3_cells
    WHERE ST_SRID(geom) <> 5070

    UNION ALL

    -- 9. Split leakage: one incident assigned to more than one split.
    SELECT
        'split_incident_overlap',
        'hard',
        count(*),
        'An Incident_C appears in multiple splits'
    FROM (
        SELECT incident_c
        FROM features.fire_splits
        GROUP BY incident_c
        HAVING count(DISTINCT split) > 1
    ) x

    UNION ALL

    -- 10. Predictions for incidents with no split assignment.
    SELECT
        'prediction_without_split',
        'hard',
        count(*),
        'h3_snapshots has predictions for an incident absent from fire_splits'
    FROM (
        SELECT DISTINCT s.incident_c
        FROM features.h3_snapshots s
        LEFT JOIN features.fire_splits f USING (incident_c)
        WHERE s.prob IS NOT NULL AND f.incident_c IS NULL
    ) x

    UNION ALL

    -- 11. Probability outside [0, 1].
    SELECT
        'probability_out_of_range',
        'hard',
        count(*),
        'prob < 0 or prob > 1'
    FROM features.h3_snapshots
    WHERE prob IS NOT NULL AND (prob < 0 OR prob > 1)

    UNION ALL

    -- 12. Acreage vs geometry mismatch > 25% (soft: smoothing/slivers are common).
    SELECT
        'acreage_geometry_mismatch_25pct',
        'soft',
        count(*),
        'Abs(acres - geometric acres) / NULLIF(acres,0) > 0.25'
    FROM nirops.perimeters
    WHERE acres IS NOT NULL
      AND acres > 0
      AND abs(acres - ST_Area(geom::geography) / 4046.8564224) / acres > 0.25

    UNION ALL

    -- 13. Zero-growth pairs (legitimate, but should be inspected).
    SELECT
        'zero_growth_pairs',
        'soft',
        count(*),
        'Consecutive perimeters with empty ST_Difference'
    FROM nirops.zero_growth_pairs

    UNION ALL

    -- 14. Incident with fewer than two snapshots.
    SELECT
        'incident_too_short',
        'soft',
        count(*),
        'Incident has < 2 perimeters and cannot form a growth pair'
    FROM nirops.incidents
    WHERE snapshot_count < 2

    UNION ALL

    -- 15. Missing region assignment.
    SELECT
        'incident_missing_region',
        'soft',
        count(*),
        'region IS NULL; spatial split cannot be assigned'
    FROM nirops.incidents
    WHERE region IS NULL

    UNION ALL

    -- 16. Long gaps between snapshots (> 7 days).
    SELECT
        'long_snapshot_gap_7d',
        'soft',
        count(*),
        'dt_hours > 168; lead-time stratification needed'
    FROM nirops.growth_pairs
    WHERE dt_hours > 168

    UNION ALL

    -- 17. Growth pairs with negative geometric growth (should be impossible
    --     after ST_Difference, but catches geometry repair artifacts).
    SELECT
        'negative_growth_area',
        'soft',
        count(*),
        'growth_acres < 0'
    FROM nirops.growth_pairs
    WHERE growth_acres < 0

    UNION ALL

    -- 18. Incident spans multiple years (temporal split ambiguity).
    SELECT
        'incident_multi_year',
        'soft',
        count(*),
        'year_first <> year_last; assign by first observed year and document'
    FROM nirops.incidents
    WHERE year_first IS NOT NULL
      AND year_last IS NOT NULL
      AND year_first <> year_last

    UNION ALL

    -- 19. H3 cells with zero area (degenerate geometry).
    SELECT
        'h3_zero_area',
        'soft',
        count(*),
        'area_m2 is null or <= 0'
    FROM features.h3_cells
    WHERE area_m2 IS NULL OR area_m2 <= 0

    UNION ALL

    -- 20. Fire splits that cover fewer than all incidents with growth pairs.
    SELECT
        'incident_without_split',
        'soft',
        count(*),
        'Incident has growth pairs but no fire_splits row'
    FROM (
        SELECT DISTINCT g.incident_c
        FROM nirops.growth_pairs g
        LEFT JOIN features.fire_splits f USING (incident_c)
        WHERE f.incident_c IS NULL
    ) x

)
SELECT
    check_name,
    severity,
    violations,
    CASE
        WHEN severity = 'hard' AND violations > 0 THEN 'FAIL'
        WHEN violations > 0 THEN 'WARN'
        ELSE 'PASS'
    END AS status,
    detail
FROM checks
ORDER BY
    CASE severity WHEN 'hard' THEN 0 ELSE 1 END,
    violations DESC,
    check_name;

-- Persist the results for the run log.
DELETE FROM audit.validation_results;
INSERT INTO audit.validation_results (check_name, severity, violations, detail)
SELECT check_name, severity, violations, detail
FROM audit.v_latest_checks;

INSERT INTO audit.ingest_log (stage, finished_at, rows_in, rows_out, status, detail)
SELECT
    '04_checks',
    now(),
    (SELECT count(*) FROM audit.v_latest_checks),
    (SELECT count(*) FROM audit.v_latest_checks WHERE status = 'PASS'),
    CASE
        WHEN EXISTS (SELECT 1 FROM audit.v_latest_checks WHERE status = 'FAIL') THEN 'failed'
        WHEN EXISTS (SELECT 1 FROM audit.v_latest_checks WHERE status = 'WARN') THEN 'warning'
        ELSE 'ok'
    END,
    jsonb_build_object(
        'hard_failures', (SELECT count(*) FROM audit.v_latest_checks WHERE status = 'FAIL'),
        'warnings', (SELECT count(*) FROM audit.v_latest_checks WHERE status = 'WARN')
    );

COMMIT;
