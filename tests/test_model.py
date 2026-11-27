"""The NeMo path: loading a Parakeet model and transcribing with it.

These run only with the nemo extra installed, since they load a real model on the CPU, and the
transcription test also needs espeak-ng to speak its recording. FREETRANSCRIBE_TEST_MODEL picks
the model, by default nvidia/parakeet-tdt-0.6b-v3, which Hugging Face downloads on first use.
"""

import importlib.util
import io
import os
import shutil
import subprocess
import unittest
from pathlib import Path

import soundfile

from freetranscribe.parakeet import load_model, transcribe
from freetranscribe.parakeet.decode import ATTENTION_CONTEXT

MODEL = os.environ.get("FREETRANSCRIBE_TEST_MODEL", "nvidia/parakeet-tdt-0.6b-v3")
SENTENCE = "the quick brown fox jumps over the lazy dog"


def spoken(text: str) -> tuple:
    """`text` read by espeak-ng, as float samples and their rate."""
    result = subprocess.run(["espeak-ng", "-s", "140", "--stdout", text], capture_output=True,
                            check=True)
    return soundfile.read(io.BytesIO(result.stdout), dtype="float32")


@unittest.skipUnless(importlib.util.find_spec("nemo") and importlib.util.find_spec("torch"),
                     "needs the nemo extra")
class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asr = load_model(MODEL, device="cpu")

    def test_a_hugging_face_model_loads_with_local_attention_and_greedy_decoding(self):
        encoder = self.asr.cfg.encoder
        self.assertEqual(encoder.self_attention_model, "rel_pos_local_attn")
        self.assertEqual(list(encoder.att_context_size), list(ATTENTION_CONTEXT))
        self.assertEqual(self.asr.cfg.decoding.strategy, "greedy_batch")

    def test_the_published_nemo_file_restores(self):
        from huggingface_hub import snapshot_download

        nemo_file = next(Path(snapshot_download(MODEL)).glob("*.nemo"))
        restored = load_model(str(nemo_file), device="cpu")
        self.assertEqual(restored.cfg.encoder.self_attention_model, "rel_pos_local_attn")

    @unittest.skipUnless(shutil.which("espeak-ng"), "needs espeak-ng")
    def test_a_recording_cut_into_pieces_keeps_every_word_once_in_order(self):
        wave, rate = spoken(f"{SENTENCE}. {SENTENCE}. {SENTENCE}.")
        result = transcribe(self.asr, wave, rate, max_seconds=4.0, overlap_seconds=1.0)
        self.assertGreater(len(result["pieces"]), 1)
        words = [word["word"].strip(".,").lower() for word in result["words"]]
        self.assertEqual(words, SENTENCE.split() * 3)
        starts = [word["start"] for word in result["words"]]
        self.assertEqual(starts, sorted(starts))
        self.assertLessEqual(result["words"][-1]["end"], len(wave) / rate + 0.1)
        self.assertEqual(result["text"].split(), [word["word"] for word in result["words"]])


if __name__ == "__main__":
    unittest.main()
