import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "download_buckeye.py"
SPEC = importlib.util.spec_from_file_location("download_buckeye_script", SCRIPT_PATH)
download_buckeye_script = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(download_buckeye_script)


class TestDownloadBuckeyeScript(unittest.TestCase):
    def test_defaults_to_two_audio_files(self):
        with patch.object(sys, "argv", ["download_buckeye.py"]):
            args = download_buckeye_script.parse_args()

        self.assertEqual(args.max_audio_files, 2)
        self.assertFalse(args.all_audio_files)

    def test_all_audio_files_disables_default_limit(self):
        with patch.object(sys, "argv", ["download_buckeye.py", "--all-audio-files"]):
            args = download_buckeye_script.parse_args()

        self.assertEqual(args.max_audio_files, 2)
        self.assertTrue(args.all_audio_files)


if __name__ == "__main__":
    unittest.main()
