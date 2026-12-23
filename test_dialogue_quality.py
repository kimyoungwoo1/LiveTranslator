import numpy as np
import sys
import unittest
from unittest.mock import Mock, patch

try:
    import pyaudiowpatch
except ImportError:
    with patch.dict(sys.modules, {"pyaudiowpatch": Mock()}):
        import streaming_pipeline as sp
else:
    import streaming_pipeline as sp


class Dialogue(unittest.TestCase):
    def test_overlap(self):
        b = sp.TimedSentenceBuffer(4)
        b.add_words([(0, .5, "favor.", .8)])
        self.assertEqual(b.add_words([(.1, .5, "favour.", .9)], final=True), [("favour.", "en")])

    def test_restart(self):
        b = sp.TimedSentenceBuffer(4)
        b.add_words([(0, .5, "difficult.", .9)])
        self.assertEqual(b.add_words([(.1, .5, "difficult,", .8), (.6, .8, "but", .8)],
                                     final=True), [("difficult, but", "en")])

    def test_repeat(self):
        b = sp.TimedSentenceBuffer(4)
        self.assertEqual(b.add_words([(0, .2, "very", .9), (.2, .4, "very", .9)],
                                     final=True), [("very very", "en")])

    def test_pause(self):
        b = sp.TimedSentenceBuffer(4)
        turns = b.add_words([(0, .5, "delivered", .9), (.9, 1.3, "exactly", .9),
                             (1.7, 2, "Great.", .9)], final=True)
        self.assertEqual([t[0] for t in turns], ["delivered", "exactly", "Great."])

    def test_turns(self):
        self.assertEqual(sp.split_dialogue_units("order is delivered exactly that sounds good hold on Andrea."),
                         ["order is delivered", "exactly.", "that sounds good. hold on Andrea."])
        self.assertEqual(len(sp.split_dialogue_units("this time that's great Junco I appreciate your help and And we appreciate your business, Andrea.")), 3)
        self.assertEqual(sp.split_dialogue_units("Tell me exactly when."), ["Tell me exactly when."])

    def test_names(self):
        known = set()
        sp.normalize_names("Hi Junko.", known)
        self.assertEqual(sp.normalize_names("Thank you, Junco.", known), "Thank you, Junko.")
        self.assertEqual(sp.normalize_names("Junco arrived.", known), "Junco arrived.")

    def test_terms(self):
        terms = sp.parse_terms("ZPA = ZPA\nApp Connector = 앱 커넥터")
        self.assertIn("앱 커넥터", sp.term_hints("app connector", terms))
        self.assertFalse(sp.term_hints("ZPAs", terms))
        with self.assertRaises(ValueError):
            sp.parse_terms("ZPA=A\nzpa=B")

    def test_fast_path(self):
        backend = sp.HyMT2Backend.__new__(sp.HyMT2Backend)
        backend.model_version = "Hy-MT3"
        backend.translate = Mock(return_value="번역입니다.")
        self.assertEqual(backend.translate_final("Exactly.", "en"), "맞습니다.")
        self.assertIn("메일", backend.translate_final("I'll keep an eye out for it.", "en",
                                                   previous_source="I'll email you the order."))
        backend.translate.assert_not_called()
        backend.user_terms = {"Exactly": "정확합니다"}
        backend.translate_final("Exactly.", "en")
        backend.translate.assert_called_once()

    def test_review(self):
        self.assertEqual(sp._prefer_review("60 days", "60일로 할게.", "30일로 하겠습니다."), "60일로 할게.")
        self.assertEqual(sp._prefer_review("60 days", "60일로 할게.", "60일로 하겠습니다."), "60일로 하겠습니다.")
        prompt = sp._build_hym3_prompt("Extend the payment terms.", "en")
        self.assertIn("지급 기한", prompt)
        self.assertIn("존댓말", prompt)

    def test_pitch_cue(self):
        t = np.arange(3200) / 16000
        tone = np.sin(2*np.pi*120*t)
        words = [(0, .2, "done", .9), (.3, .5, "exactly", .9)]
        for tail, count in [(np.zeros_like(t), 1), (tone, 1), (np.sin(2*np.pi*210*t), 2)]:
            signal = np.concatenate([tone, np.zeros(1600), tail])
            b = sp.TimedSentenceBuffer(4)
            self.assertEqual(len(b.add_words(words, final=True, audio=signal)), count)
