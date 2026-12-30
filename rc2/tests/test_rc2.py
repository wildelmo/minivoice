"""Check the distributed RC2 files. Run from the rc2 folder."""

from hashlib import sha256
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import wave

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import torch

from minivoice2 import studio
from minivoice2.voice import MODELS, Speaker, plan, render


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.speaker = Speaker()

    def words(self, text):
        audio, parts = render(self.speaker, text)
        with wave.open(io.BytesIO(audio)) as sound:
            self.assertEqual(sound.getparams()[:3], (1, 2, 22050))
            self.assertTrue(any(sound.readframes(sound.getnframes())))
        return [tuple(w) for p in parts for w in p["words"]]

    def test_files_match_the_manifest(self):
        files = json.loads((MODELS / "manifest.json").read_text("utf8"))
        self.assertEqual(set(files), {"voice.bin", "finisher.pt", "forms.pt"})
        for name, record in files.items():
            raw = (MODELS / name).read_bytes()
            self.assertEqual((len(raw), sha256(raw).hexdigest()), (record["bytes"], record["sha256"]))

    def test_context_changes_the_reading(self):
        self.assertIn(("Tears", "T IY1 R Z"), self.words("Tears filled her eyes."))
        self.assertIn(("tears", "T EH1 R Z"), self.words("He tears the paper in half."))
        self.assertIn(("says", "S EH1 Z"), self.words("She says it is fine."))

    def test_a_long_sentence_is_one_passage(self):
        text = ("He could see among the trees the top of the big oak, but although he looked in every direction, "
                "the little house that belonged to the child by the river was nowhere to be seen that morning, "
                "and he sat down on a stone.")
        self.assertEqual(len(plan(text)), 1)
        self.assertGreater(len(plan(text)[0][0].segments), 1)

    def test_playback_is_repeatable(self):
        self.assertEqual(self.speaker.wav("Read this again."), self.speaker.wav("Read this again."))

    def test_rejects_empty_text(self):
        for text in ("", "   ", "..."):
            with self.assertRaises(ValueError):
                plan(text)

    def test_command_line_writes_one_new_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hello.wav"
            command = [sys.executable, "-B", "-m", "minivoice2", "Open the new file.", "--output", str(path)]
            self.assertEqual(subprocess.run(command, cwd=HERE, capture_output=True).returncode, 0)
            before = path.read_bytes()
            self.assertEqual(subprocess.run(command, cwd=HERE, capture_output=True).returncode, 1)
            self.assertEqual(path.read_bytes(), before)

    def test_studio_speaks_and_stops_after_its_tab_closes(self):
        server = studio.serve(0, lambda: self.speaker)
        server.grace = 1
        port = server.server_address[1]
        running = threading.Thread(target=server.serve_forever)
        running.start()
        try:
            tab = HTTPConnection("127.0.0.1", port, timeout=5)
            tab.request("GET", "/open")
            tab.getresponse()
            page = HTTPConnection("127.0.0.1", port, timeout=60)
            page.request("GET", "/")
            self.assertIn(b"Mini Voice", page.getresponse().read())
            headers = {"Origin": f"http://127.0.0.1:{port}", "X-Studio": "1"}
            page = HTTPConnection("127.0.0.1", port, timeout=60)
            page.request("POST", "/read", json.dumps(dict(id="1", text="Hello there.")), headers)
            answer = page.getresponse()
            self.assertEqual(answer.status, 200)
            self.assertEqual(len(json.loads(answer.read())["parts"]), 1)
            page = HTTPConnection("127.0.0.1", port, timeout=5)
            page.request("POST", "/read", "{}")
            self.assertEqual(page.getresponse().status, 403)
            tab.sock.close() if tab.sock else None
            tab.close()
            running.join(15)
            self.assertFalse(running.is_alive())
        finally:
            if running.is_alive():
                server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
