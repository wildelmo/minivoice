"""Check the actual distributed files from the project root."""
import io
import json
import os
import sys
import unittest
import wave
from subprocess import check_output

import torch

from minivoice.reader import Voices, render
from minivoice.voice import MODELS, verified


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.voices = Voices()

    def test_assets_match_manifest(self):
        assets = json.loads((MODELS / "manifest.json").read_text(encoding="utf8"))
        self.assertEqual(len(assets), 8)
        for name in assets:
            with self.subTest(file=name):
                self.assertGreater(verified(MODELS / name), 0)

    def test_complete_script_for_each_voice(self):
        expected = {"trial3", "trial3_8", "pattern", "pattern_8"}
        if os.name == "nt":
            expected.update({"harmonic", "mixed"})
        self.assertEqual(set(self.voices.catalog), expected)
        for key in expected:
            with self.subTest(voice=key):
                data = render(self.voices, key, "Check the build.\n\nOpen the new file.")
                with wave.open(io.BytesIO(data)) as audio:
                    self.assertEqual(audio.getparams()[:3], (1, 2, 22050))
                    pcm = audio.readframes(audio.getnframes())
                    self.assertIn(bytes(22050 * 440 // 1000 * 2), pcm)
                    self.assertTrue(any(pcm))

    @unittest.skipUnless(sys.platform == "win32", "Windows executable")
    def test_windows_cli_version(self):
        for name in ("harmonic09", "mixed02"):
            exe = MODELS / name / "minivoice.exe"
            self.assertEqual(check_output([str(exe), "--version"], text=True).strip(),
                             "Mini Voice 1.0.0 (CPU)")
