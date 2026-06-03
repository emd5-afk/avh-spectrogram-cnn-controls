"""Tests for avh_spectro.lab_notebook."""

import unittest
from pathlib import Path
import tempfile

from avh_spectro.lab_notebook import LabNotebook


class TestLabNotebookExperiments(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_notebook.db"
        self.nb = LabNotebook(self.db_path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_start_experiment_returns_id(self):
        exp_id = self.nb.start_experiment(
            experiment_name="test_run",
            model_name="small_mel_cnn",
        )
        self.assertIsInstance(exp_id, str)
        self.assertTrue(len(exp_id) > 0)

    def test_start_sets_running_status(self):
        exp_id = self.nb.start_experiment("run1", "small_mel_cnn")
        experiments = self.nb.list_experiments()
        self.assertEqual(len(experiments), 1)
        self.assertEqual(experiments[0]["status"], "running")

    def test_finish_updates_status(self):
        exp_id = self.nb.start_experiment("run2", "small_mel_cnn")
        self.nb.finish_experiment(exp_id, status="completed")
        experiments = self.nb.list_experiments()
        self.assertEqual(experiments[0]["status"], "completed")

    def test_finish_failed_status(self):
        exp_id = self.nb.start_experiment("run3", "small_mel_cnn")
        self.nb.finish_experiment(exp_id, status="failed", notes="Loss diverged.")
        experiments = self.nb.list_experiments()
        self.assertEqual(experiments[0]["status"], "failed")
        self.assertEqual(experiments[0]["notes"], "Loss diverged.")

    def test_invalid_status_raises(self):
        exp_id = self.nb.start_experiment("run4", "small_mel_cnn")
        with self.assertRaises(ValueError):
            self.nb.finish_experiment(exp_id, status="unknown")

    def test_hyperparams_stored(self):
        exp_id = self.nb.start_experiment(
            experiment_name="hparam_run",
            model_name="small_mel_cnn",
            task_name="avh_vs_control",
            learning_rate=0.0003,
            batch_size=32,
            max_epochs=50,
            weight_decay=0.0001,
            dropout=0.3,
        )
        experiments = self.nb.list_experiments()
        exp = experiments[0]
        self.assertAlmostEqual(exp["learning_rate"], 0.0003)
        self.assertEqual(exp["batch_size"], 32)
        self.assertEqual(exp["max_epochs"], 50)
        self.assertAlmostEqual(exp["weight_decay"], 0.0001)
        self.assertAlmostEqual(exp["dropout"], 0.3)
        self.assertEqual(exp["task_name"], "avh_vs_control")


class TestLabNotebookResults(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_notebook.db"
        self.nb = LabNotebook(self.db_path)
        self.exp_id = self.nb.start_experiment("results_run", "small_mel_cnn")

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_record_results_returns_id(self):
        result_id = self.nb.record_results(
            self.exp_id,
            split_name="val",
            epoch=10,
            auroc=0.85,
            f1=0.78,
        )
        self.assertIsInstance(result_id, str)

    def test_get_results_returns_recorded_metrics(self):
        self.nb.record_results(
            self.exp_id,
            split_name="test",
            auroc=0.88,
            auprc=0.80,
            f1=0.76,
            balanced_accuracy=0.75,
            sensitivity=0.72,
            specificity=0.78,
        )
        results = self.nb.get_results(self.exp_id)
        self.assertEqual(len(results), 1)
        r = results[0]
        self.assertEqual(r["split_name"], "test")
        self.assertAlmostEqual(r["auroc"], 0.88)
        self.assertAlmostEqual(r["f1"], 0.76)

    def test_multiple_results_per_experiment(self):
        for epoch in range(1, 4):
            self.nb.record_results(self.exp_id, split_name="val", epoch=epoch, loss=1.0 / epoch)
        results = self.nb.get_results(self.exp_id)
        self.assertEqual(len(results), 3)


class TestLabNotebookEntries(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_notebook.db"
        self.nb = LabNotebook(self.db_path)
        self.exp_id = self.nb.start_experiment("entries_run", "small_mel_cnn")

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_add_entry_returns_id(self):
        entry_id = self.nb.add_entry("Initial observation.")
        self.assertIsInstance(entry_id, str)

    def test_entry_associated_with_experiment(self):
        self.nb.add_entry("Overfitting at epoch 15.", experiment_id=self.exp_id)
        entries = self.nb.get_entries(experiment_id=self.exp_id)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["summary"], "Overfitting at epoch 15.")

    def test_entry_types(self):
        for etype in ("observation", "failure", "success", "model_change", "todo"):
            self.nb.add_entry(f"A {etype}.", entry_type=etype)
        for etype in ("observation", "failure", "success", "model_change", "todo"):
            entries = self.nb.get_entries(entry_type=etype)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["entry_type"], etype)

    def test_invalid_entry_type_raises(self):
        with self.assertRaises(ValueError):
            self.nb.add_entry("Bad entry.", entry_type="unknown_type")

    def test_global_entry_not_tied_to_experiment(self):
        self.nb.add_entry("General note about dataset quality.")
        # get_entries() with no filter returns all entries
        entries = self.nb.get_entries()
        self.assertGreater(len(entries), 0)
        # The entry added without an experiment_id should have experiment_id=None
        global_entries = [e for e in entries if e["experiment_id"] is None]
        self.assertEqual(len(global_entries), 1)
        self.assertEqual(global_entries[0]["summary"], "General note about dataset quality.")

    def test_failure_entry_with_details(self):
        self.nb.add_entry(
            "Batch size 128 caused OOM on GPU.",
            entry_type="failure",
            experiment_id=self.exp_id,
            details="RuntimeError: CUDA out of memory at epoch 3.",
        )
        entries = self.nb.get_entries(experiment_id=self.exp_id, entry_type="failure")
        self.assertEqual(len(entries), 1)
        self.assertIn("CUDA", entries[0]["details"])


class TestLabNotebookSummary(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_notebook.db"
        self.nb = LabNotebook(self.db_path)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_summary_empty(self):
        text = self.nb.summary()
        self.assertIn("No experiments recorded", text)

    def test_summary_contains_experiment_name(self):
        exp_id = self.nb.start_experiment(
            "summary_test_run", "small_mel_cnn", learning_rate=0.001, batch_size=64
        )
        self.nb.record_results(exp_id, split_name="val", auroc=0.90, f1=0.81)
        self.nb.add_entry("Loss dropped nicely.", entry_type="success", experiment_id=exp_id)
        text = self.nb.summary()
        self.assertIn("summary_test_run", text)
        self.assertIn("0.001", text)
        self.assertIn("64", text)
        self.assertIn("auroc=0.9000", text)
        self.assertIn("success", text)


if __name__ == "__main__":
    unittest.main()
