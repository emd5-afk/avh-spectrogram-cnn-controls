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

        self.assertTrue(args.all_audio_files)

    def test_main_passes_default_two_file_limit(self):
        with patch.object(
            download_buckeye_script, "download_buckeye_mirror"
        ) as mock_download:
            with patch.object(
                sys,
                "argv",
                ["download_buckeye.py", "--acknowledge-license"],
            ):
                download_buckeye_script.main()

        self.assertEqual(mock_download.call_args.kwargs["max_audio_files"], 2)

    def test_main_passes_no_limit_when_all_audio_files_selected(self):
        with patch.object(
            download_buckeye_script, "download_buckeye_mirror"
        ) as mock_download:
            with patch.object(
                sys,
                "argv",
                ["download_buckeye.py", "--acknowledge-license", "--all-audio-files"],
            ):
                download_buckeye_script.main()

        self.assertIsNone(mock_download.call_args.kwargs["max_audio_files"])


if __name__ == "__main__":
    unittest.main()
