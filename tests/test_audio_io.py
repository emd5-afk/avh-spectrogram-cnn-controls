import math
import tempfile
import unittest
import wave
from array import array
from pathlib import Path

from avh_spectro.preprocessing.audio_io import load_mono_resampled


class TestAudioIO(unittest.TestCase):
    def test_load_mono_resampled_normalizes_and_resamples(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "sample.wav"

            sr = 8000
            duration_sec = 1
            n = sr * duration_sec
            left = [int(10000 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(n)]
            right = [int(5000 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(n)]

            interleaved = array("h")
            for l, r in zip(left, right):
                interleaved.extend([l, r])

            with wave.open(str(wav_path), "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(sr)
                wav.writeframes(interleaved.tobytes())

            samples, out_sr = load_mono_resampled(str(wav_path), target_sr=16000)

            self.assertEqual(out_sr, 16000)
            self.assertTrue(15000 <= len(samples) <= 17000)
            self.assertLessEqual(max(abs(x) for x in samples), 1.0)


if __name__ == "__main__":
    unittest.main()
