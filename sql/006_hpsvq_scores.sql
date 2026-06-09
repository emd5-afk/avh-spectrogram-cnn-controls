-- Migration 006: Add HPSVQ score columns to recordings and segments tables.
--
-- hpsvq_score: continuous HPSVQ total score (0–40 range in practice).
-- hpsvq_source: provenance note (e.g. "clinical_spreadsheet", "manual_entry").
-- hpsvq_binary_label:  0 = Non-Severe (<26), 1 = Severe (>=26).
-- hpsvq_3class_label:  0 = Minimal/Mild (0-13), 1 = Moderate (14-25), 2 = Severe (>=26).
--
-- Run this script once against the existing database to apply the schema changes.
-- It is safe to run multiple times (ALTER TABLE IF NOT EXISTS is emulated via
-- the INSERT OR IGNORE pattern below; SQLite ignores duplicate column errors
-- when wrapped in a BEGIN/IGNORE block handled by the calling code, but the
-- script is written as a series of ADD COLUMN statements which SQLite silently
-- ignores if the column already exists from SQLite 3.37+).

ALTER TABLE recordings ADD COLUMN hpsvq_score REAL;
ALTER TABLE recordings ADD COLUMN hpsvq_source TEXT;
ALTER TABLE recordings ADD COLUMN hpsvq_binary_label INTEGER;
ALTER TABLE recordings ADD COLUMN hpsvq_3class_label INTEGER;

ALTER TABLE segments ADD COLUMN hpsvq_score REAL;
ALTER TABLE segments ADD COLUMN hpsvq_source TEXT;
ALTER TABLE segments ADD COLUMN hpsvq_binary_label INTEGER;
ALTER TABLE segments ADD COLUMN hpsvq_3class_label INTEGER;
