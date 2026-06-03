import sys
import types
import unittest
from unittest.mock import patch

if "huggingface_hub" not in sys.modules:
    fake_huggingface_hub = types.ModuleType("huggingface_hub")

    def _unexpected_list_repo_files(*args, **kwargs):
        raise AssertionError("list_repo_files should be patched in tests")

    fake_huggingface_hub.list_repo_files = _unexpected_list_repo_files
    sys.modules["huggingface_hub"] = fake_huggingface_hub

from avh_spectro.ingest.ingest_buckeye import resolve_audio_download_selection


class TestIngestBuckeye(unittest.TestCase):
    def test_limit_selects_first_two_audio_files(self):
        with patch(
            "huggingface_hub.list_repo_files",
            return_value=["notes.txt", "z.wav", "a.wav", "b.flac"],
        ):
            selected = resolve_audio_download_selection(
                repo_id="example/buckeye",
                max_audio_files=2,
            )

        self.assertEqual(selected, ["a.wav", "b.flac"])

    def test_allow_patterns_apply_before_limit(self):
        with patch(
            "huggingface_hub.list_repo_files",
            return_value=["spk2/c.wav", "spk1/b.wav", "spk1/a.wav", "spk1/readme.txt"],
        ):
            selected = resolve_audio_download_selection(
                repo_id="example/buckeye",
                allow_patterns=["spk1/*.wav"],
                max_audio_files=2,
            )

        self.assertEqual(selected, ["spk1/a.wav", "spk1/b.wav"])

    def test_raises_when_no_audio_files_match(self):
        with patch(
            "huggingface_hub.list_repo_files",
            return_value=["notes.txt", "spk1/readme.md"],
        ):
            with self.assertRaisesRegex(
                RuntimeError, "No Buckeye audio files matched the requested filters."
            ):
                resolve_audio_download_selection(
                    repo_id="example/buckeye",
                    allow_patterns=["spk1/*.wav"],
                    max_audio_files=2,
                )


if __name__ == "__main__":
    unittest.main()
