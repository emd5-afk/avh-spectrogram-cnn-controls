import unittest

from avh_spectro.preprocessing.spectrograms import LogMelSpec


class TestSpectrograms(unittest.TestCase):
    def test_logmel_requires_torchaudio_when_missing(self):
        try:
            spec = LogMelSpec()
        except ImportError:
            self.assertTrue(True)
            return

        try:
            import torch
        except Exception:
            self.skipTest("torch unavailable")

        x = torch.randn(1, 16000)
        out = spec(x)
        self.assertEqual(out.ndim, 3)


if __name__ == "__main__":
    unittest.main()
