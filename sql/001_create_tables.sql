CREATE TABLE IF NOT EXISTS recordings (
    recording_id TEXT PRIMARY KEY,
    dataset TEXT NOT NULL,
    source_path TEXT NOT NULL,
    speaker_id TEXT,
    participant_id TEXT,
    label INTEGER,
    label_name TEXT,
    duration_sec REAL,
    sample_rate INTEGER,
    n_channels INTEGER,
    transcript TEXT,
    has_transcript INTEGER,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    segment_id TEXT PRIMARY KEY,
    recording_id TEXT NOT NULL,
    dataset TEXT NOT NULL,
    speaker_id TEXT,
    participant_id TEXT,
    label INTEGER,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    duration_sec REAL NOT NULL,
    segment_path TEXT NOT NULL,
    FOREIGN KEY(recording_id) REFERENCES recordings(recording_id)
);

CREATE TABLE IF NOT EXISTS audio_qc (
    segment_id TEXT PRIMARY KEY,
    rms REAL,
    peak REAL,
    zero_crossing_rate REAL,
    spectral_centroid REAL,
    spectral_bandwidth REAL,
    speech_fraction REAL,
    clipping_fraction REAL,
    qc_json TEXT,
    FOREIGN KEY(segment_id) REFERENCES segments(segment_id)
);

CREATE TABLE IF NOT EXISTS spectrograms (
    spectrogram_id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL,
    spec_type TEXT NOT NULL,
    n_mels INTEGER,
    n_fft INTEGER,
    hop_length INTEGER,
    image_path TEXT,
    tensor_path TEXT,
    FOREIGN KEY(segment_id) REFERENCES segments(segment_id)
);

CREATE TABLE IF NOT EXISTS splits (
    segment_id TEXT PRIMARY KEY,
    split_name TEXT NOT NULL,
    split_version TEXT NOT NULL,
    group_id TEXT NOT NULL,
    FOREIGN KEY(segment_id) REFERENCES segments(segment_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    task_name TEXT NOT NULL,
    y_true INTEGER,
    y_prob REAL,
    y_pred INTEGER,
    split_name TEXT,
    created_at TEXT,
    FOREIGN KEY(segment_id) REFERENCES segments(segment_id)
);
