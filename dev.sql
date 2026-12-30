SELECT
    e.id AS run_id,
    e.settings->'chunkers'->>'.py' AS chunking,
    e.status,
    COUNT(r.id) AS completed,
    e.expected_count - COUNT(r.id) AS pending,
    COUNT(*) FILTER (WHERE r.outcome = 'scored') AS scored,
    COUNT(*) FILTER (WHERE r.outcome = 'error') AS errors,
    ROUND(SUM(m.index_seconds)::numeric / 60, 2) AS indexing_minutes
FROM evaluation_runs e
LEFT JOIN evaluation_results r ON r.run_id = e.id
LEFT JOIN retrieval_measurements m ON m.result_id = r.id
WHERE e.id IN (3, 4)
GROUP BY e.id
ORDER BY e.id;