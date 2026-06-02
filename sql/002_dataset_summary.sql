SELECT dataset,
       COUNT(*) AS recording_count,
       COUNT(DISTINCT COALESCE(speaker_id, participant_id)) AS unique_speakers,
       SUM(COALESCE(duration_sec, 0.0)) AS total_duration_sec
FROM recordings
GROUP BY dataset
ORDER BY dataset;
