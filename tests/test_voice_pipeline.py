from __future__ import annotations

import sys
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf


AUTOMATION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AUTOMATION_DIR))

import voice_pipeline as pipeline  # noqa: E402


class NamingTests(unittest.TestCase):
    def test_pitch_code(self) -> None:
        self.assertEqual(pipeline.pitch_code(8), "key_p08")
        self.assertEqual(pipeline.pitch_code(0), "key_p00")
        self.assertEqual(pipeline.pitch_code(-3), "key_m03")

    def test_safe_title_replaces_windows_characters(self) -> None:
        self.assertEqual(pipeline.safe_title('A:B/C?'), "A_B_C_")


class AudioIntegrationTests(unittest.TestCase):
    def make_tone(self, path: Path, frequency: float, channels: int) -> None:
        sample_rate = pipeline.TARGET_SAMPLE_RATE
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        signal = (0.1 * np.sin(2 * np.pi * frequency * time)).astype(np.float32)
        audio = signal if channels == 1 else np.column_stack([signal, signal])
        sf.write(path, audio, sample_rate, subtype="PCM_24")

    def test_pitch_shift_and_mix(self) -> None:
        root = AUTOMATION_DIR / f".test-work-{uuid.uuid4().hex}"
        root.mkdir()
        try:
            vocal = root / "vocal.wav"
            instrumental = root / "instrumental.wav"
            shifted_vocal = root / "shifted_vocal.wav"
            shifted_instrumental = root / "shifted_instrumental.wav"
            self.make_tone(vocal, 220.0, 2)
            self.make_tone(instrumental, 440.0, 2)
            logger = pipeline.RunLogger(root / "test.log", dry_run=False)
            pipeline.pitch_shift_audio(vocal, shifted_vocal, 3, logger)
            pipeline.pitch_shift_audio(instrumental, shifted_instrumental, 3, logger)
            vocal_info = sf.info(shifted_vocal)
            instrumental_info = sf.info(shifted_instrumental)
            self.assertEqual(vocal_info.samplerate, pipeline.TARGET_SAMPLE_RATE)
            self.assertEqual(vocal_info.frames, instrumental_info.frames)

            converted = root / "converted_mono.wav"
            self.make_tone(converted, 261.63, 1)
            mix = root / "mix" / "mix_auto_v01.wav"
            preview = root / "mix" / "mix_preview.mp3"
            delivery = root / "delivery" / "auto_mix.flac"
            pipeline.auto_mix(
                shifted_instrumental,
                converted,
                mix,
                preview,
                delivery,
                -2.0,
                0.0,
                pipeline.get_tools(),
                logger,
                False,
            )
            self.assertTrue(mix.is_file())
            self.assertTrue(preview.is_file())
            self.assertTrue(delivery.is_file())
            mix_info = pipeline.ffprobe_info(mix, pipeline.get_tools())
            self.assertEqual(mix_info["sample_rate"], pipeline.TARGET_SAMPLE_RATE)
            self.assertEqual(mix_info["channels"], 2)
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
