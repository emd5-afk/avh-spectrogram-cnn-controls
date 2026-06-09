"""Tests for HPSVQ label derivation utilities and AudioSegmentDataset task routing."""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Ensure src is on the path for direct test runs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avh_spectro.datasets.manifest_dataset import AudioSegmentDataset, _TASK_COLUMN


# ---------------------------------------------------------------------------
# HPSVQ label derivation helpers (imported from attach_hpsvq_scores.py)
# ---------------------------------------------------------------------------

# Import the standalone helper functions without importing the whole script's
# main() which requires a real DB.  We add the scripts directory temporarily.
_scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, _scripts_dir)
from attach_hpsvq_scores import derive_binary_label, derive_3class_label, load_scores


class TestHpsvqLabelDerivation(unittest.TestCase):
    # --- binary label ---
    def test_binary_non_severe_below_threshold(self):
        for score in [0, 1, 13, 14, 25, 25.9]:
            with self.subTest(score=score):
                self.assertEqual(derive_binary_label(score), 0)

    def test_binary_severe_at_and_above_threshold(self):
        for score in [26, 27, 40]:
            with self.subTest(score=score):
                self.assertEqual(derive_binary_label(score), 1)

    # --- 3-class label ---
    def test_3class_mild(self):
        for score in [0, 1, 13]:
            with self.subTest(score=score):
                self.assertEqual(derive_3class_label(score), 0)

    def test_3class_moderate(self):
        for score in [14, 20, 25]:
            with self.subTest(score=score):
                self.assertEqual(derive_3class_label(score), 1)

    def test_3class_severe(self):
        for score in [26, 30, 40]:
            with self.subTest(score=score):
                self.assertEqual(derive_3class_label(score), 2)

    # --- boundary values ---
    def test_boundary_13_is_mild(self):
        self.assertEqual(derive_3class_label(13), 0)

    def test_boundary_14_is_moderate(self):
        self.assertEqual(derive_3class_label(14), 1)

    def test_boundary_25_is_moderate(self):
        self.assertEqual(derive_3class_label(25), 1)

    def test_boundary_26_is_severe(self):
        self.assertEqual(derive_3class_label(26), 2)


class TestLoadScores(unittest.TestCase):
    def _make_csv(self, content: str) -> str:
        import tempfile, os
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w") as fh:
            fh.write(content)
        return path

    def test_load_basic_csv(self):
        import os
        csv_content = "participant_id,hpsvq_score\nP001,8\nP002,30\n"
        path = self._make_csv(csv_content)
        try:
            scores = load_scores(path, "participant_id", "hpsvq_score", None)
        finally:
            os.unlink(path)

        self.assertIn("P001", scores)
        self.assertEqual(scores["P001"]["hpsvq_score"], 8.0)
        self.assertEqual(scores["P001"]["hpsvq_binary_label"], 0)
        self.assertEqual(scores["P001"]["hpsvq_3class_label"], 0)

        self.assertIn("P002", scores)
        self.assertEqual(scores["P002"]["hpsvq_score"], 30.0)
        self.assertEqual(scores["P002"]["hpsvq_binary_label"], 1)
        self.assertEqual(scores["P002"]["hpsvq_3class_label"], 2)

    def test_load_with_source_col(self):
        import os
        csv_content = "participant_id,hpsvq_score,hpsvq_source\nP003,20,clinical\n"
        path = self._make_csv(csv_content)
        try:
            scores = load_scores(path, "participant_id", "hpsvq_score", "hpsvq_source")
        finally:
            os.unlink(path)
        self.assertEqual(scores["P003"]["hpsvq_source"], "clinical")

    def test_load_missing_score_col_raises(self):
        import os
        csv_content = "participant_id,wrong_col\nP001,8\n"
        path = self._make_csv(csv_content)
        try:
            with self.assertRaises(ValueError):
                load_scores(path, "participant_id", "hpsvq_score", None)
        finally:
            os.unlink(path)

    def test_load_skips_empty_score(self):
        import os
        csv_content = "participant_id,hpsvq_score\nP001,\nP002,15\n"
        path = self._make_csv(csv_content)
        try:
            scores = load_scores(path, "participant_id", "hpsvq_score", None)
        finally:
            os.unlink(path)
        self.assertNotIn("P001", scores)
        self.assertIn("P002", scores)

    def test_load_skips_non_numeric_score(self):
        import os
        csv_content = "participant_id,hpsvq_score\nP001,N/A\nP002,20\n"
        path = self._make_csv(csv_content)
        try:
            scores = load_scores(path, "participant_id", "hpsvq_score", None)
        finally:
            os.unlink(path)
        self.assertNotIn("P001", scores)
        self.assertIn("P002", scores)

    def test_load_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_scores("/nonexistent/path/scores.csv", "participant_id", "hpsvq_score", None)


# ---------------------------------------------------------------------------
# AudioSegmentDataset task routing
# ---------------------------------------------------------------------------

class TestAudioSegmentDatasetTaskRouting(unittest.TestCase):
    """Unit-test the task/column routing without loading real audio files."""

    def test_supported_tasks_listed_correctly(self):
        expected = {
            "avh_vs_control", "dataset_source",
            "hpsvq_binary", "hpsvq_3class", "hpsvq_regression",
        }
        self.assertEqual(set(_TASK_COLUMN.keys()), expected)

    def test_task_column_mapping(self):
        self.assertEqual(_TASK_COLUMN["avh_vs_control"], "label")
        self.assertEqual(_TASK_COLUMN["hpsvq_binary"], "hpsvq_binary_label")
        self.assertEqual(_TASK_COLUMN["hpsvq_3class"], "hpsvq_3class_label")
        self.assertEqual(_TASK_COLUMN["hpsvq_regression"], "hpsvq_score")
        self.assertEqual(_TASK_COLUMN["dataset_source"], "dataset_source_label")

    def test_unknown_task_raises(self):
        # Task validation happens before pandas import, so no external deps needed.
        with self.assertRaises(ValueError):
            AudioSegmentDataset.__new__(AudioSegmentDataset).__init__(
                "/fake/manifest.csv", task="not_a_real_task"
            )

    def test_init_raises_on_missing_column(self):
        """Initializing with a task whose column is absent in the CSV should raise ValueError."""
        try:
            import pandas  # noqa: F401
        except ImportError:
            self.skipTest("pandas not installed; skipping missing-column test")

        import tempfile, os

        # CSV that has 'label' but none of the hpsvq columns
        content = "segment_path,label\n/fake/seg.wav,1\n"
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w") as fh:
            fh.write(content)

        try:
            with patch("avh_spectro.preprocessing.spectrograms.LogMelSpec"):
                with self.assertRaises(ValueError):
                    AudioSegmentDataset(path, task="hpsvq_binary")
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
