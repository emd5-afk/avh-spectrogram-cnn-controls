-- Example helper query to inspect class balance at segment level.
SELECT dataset, label, COUNT(*) AS segment_count
FROM segments
GROUP BY dataset, label
ORDER BY dataset, label;
