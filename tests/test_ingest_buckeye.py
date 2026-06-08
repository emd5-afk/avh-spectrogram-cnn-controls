import sys
import types
import unittest
from unittest.mock import patch

from avh_spectro.ingest.ingest_buckeye import resolve_audio_download_selection


class TestIngestBuckeye(unittest.TestCase):
    def _patch_huggingface_hub(self, repo_files):
        fake_module = types.ModuleType("huggingface_hub")
        fake_module.list_repo_files = lambda **kwargs: repo_files
        return patch.dict(sys.modules, {"huggingface_hub": fake_module})

    def test_limit_selects_first_two_audio_files(self):
        with self._patch_huggingface_hub(["notes.txt", "z.wav", "a.wav", "b.flac"]):
            selected = resolve_audio_download_selection(
                repo_id="example/buckeye",
                max_audio_files=2,
            )

        self.assertEqual(selected, ["a.wav", "b.flac"])

    def test_allow_patterns_apply_before_limit(self):
        with self._patch_huggingface_hub(
            ["spk2/c.wav", "spk1/b.wav", "spk1/a.wav", "spk1/readme.txt"]
        ):
            selected = resolve_audio_download_selection(
                repo_id="example/buckeye",
                allow_patterns=["spk1/*.wav"],
                max_audio_files=2,
            )

        self.assertEqual(selected, ["spk1/a.wav", "spk1/b.wav"])

    def test_raises_when_no_audio_files_match(self):
        with self._patch_huggingface_hub(["notes.txt", "spk1/readme.md"]):
            with self.assertRaisesRegex(
                RuntimeError, "No Buckeye audio files matched the requested filters."
            ):
                resolve_audio_download_selection(
                    repo_id="example/buckeye",
                    allow_patterns=["spk1/*.wav"],
                    max_audio_files=2,
                )

    def test_raises_when_max_audio_files_is_zero(self):
        with self.assertRaisesRegex(RuntimeError, "max_audio_files must be at least 1."):
            resolve_audio_download_selection(
                repo_id="example/buckeye",
                max_audio_files=0,
            )


if __name__ == "__main__":
    unittest.main()
