import io
import unittest
import wave

from minivoice.reader import LIMIT, RATE, plan, render


class FakeVoices:
    catalog = {"trial3": {}}

    def read(self, key, phrase):
        return b"\x42\x01" * 500


class ScriptTests(unittest.TestCase):
    def test_split_paragraphs_sentences_and_decimals(self):
        parts = plan("It costs $2.50. Is that right?\r\n\r\nYes, it is.")
        self.assertEqual(parts, [("It costs $2.50.", 160), ("Is that right?", 440), ("Yes, it is.", 0)])

    def test_split_long_unpunctuated_passage_without_losing_words(self):
        text = " ".join(["Please check the build"] * 120)
        parts = plan(text)
        self.assertEqual(" ".join(s for s, _ in parts), text)
        self.assertGreater(len(parts), 5)
        self.assertTrue(all(len(s) <= 320 for s, _ in parts))

    def test_complete_wave_has_one_paragraph_pause_and_no_trailing_padding(self):
        with wave.open(io.BytesIO(render(FakeVoices(), "trial3", "One.\nTwo."))) as w:
            self.assertEqual(w.getparams()[:3], (1, 2, RATE))
            pause = RATE * 440 // 1000
            self.assertEqual(w.getnframes(), 1000 + pause)
            w.setpos(500)
            self.assertEqual(w.readframes(pause), bytes(pause * 2))
            self.assertNotEqual(w.readframes(500), bytes(1000))

    def test_unknown_voice_and_invalid_script(self):
        for voice, text in (("unknown", "hello"), ("trial3", "  "), ("trial3", "a" * (LIMIT + 1))):
            with self.assertRaises(ValueError):
                render(FakeVoices(), voice, text)

    def test_cancel_between_phrases(self):
        with self.assertRaises(ConnectionAbortedError):
            render(FakeVoices(), "trial3", "First. Second.", iter([False, True]).__next__)
