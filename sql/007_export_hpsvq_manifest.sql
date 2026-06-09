-- Export manifest with HPSVQ columns for HPSVQ-based training runs.
--
-- Produces one row per spectrogram (joined to segment and split assignment)
-- including all three HPSVQ label variants so training scripts can choose
-- which target column to use without re-querying the database.

SELECT
    sp.spectrogram_id,
    sp.segment_id,
    sp.spec_type,
    sp.image_path,
    sp.tensor_path,
    s.recording_id,
    s.dataset,
    s.speaker_id,
    s.participant_id,
    s.label                  AS avh_label,
    s.hpsvq_score,
    s.hpsvq_binary_label,
    s.hpsvq_3class_label,
    s.hpsvq_source,
    spl.split_name,
    spl.split_version,
    spl.group_id
FROM spectrograms sp
JOIN segments s   ON s.segment_id  = sp.segment_id
JOIN splits   spl ON spl.segment_id = sp.segment_id
WHERE s.hpsvq_score IS NOT NULL;
