SELECT
    r.id AS run_id,
    r.method,
    r.split_name,
    r.status,
    r.expected_count,
    COUNT(e.id) AS processed,
    r.expected_count - COUNT(e.id) AS remaining
FROM evaluation_runs r
LEFT JOIN evaluation_results e
    ON e.run_id = r.id
GROUP BY r.id
ORDER BY r.id DESC;