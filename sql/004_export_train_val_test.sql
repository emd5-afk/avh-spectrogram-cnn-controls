SELECT s.segment_id,
       s.recording_id,
       s.dataset,
       s.speaker_id,
       s.participant_id,
       s.label,
       s.segment_path,
       sp.split_name,
       sp.split_version,
       sp.group_id
FROM segments s
JOIN splits sp ON sp.segment_id = s.segment_id;
