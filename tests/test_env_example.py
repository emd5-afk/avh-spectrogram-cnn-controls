import unittest
from pathlib import Path


class TestEnvExample(unittest.TestCase):
    def test_expected_keys_are_on_separate_lines(self):
        env_path = Path(__file__).resolve().parents[1] / ".env.example"
        assignments = {}

        for line in env_path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            self.assertIn("=", line, f"Malformed assignment in {env_path.name}: {line!r}")
            key, value = line.split("=", 1)
            assignments[key] = value

        self.assertEqual(assignments["BUCKEYE_USERNAME"], "your-buckeye-username")
        self.assertEqual(assignments["BUCKEYE_PASSWORD"], "your-buckeye-password")
        self.assertIn("HF_TOKEN", assignments)
        self.assertIn("MLFLOW_TRACKING_URI", assignments)


if __name__ == "__main__":
    unittest.main()
