"""Regression tests for v0.13.3, from a user-reported two-speaker phone call."""
from types import SimpleNamespace
import unittest
from unittest import mock

from test_quality_pipeline import load_pipeline


class DialogueFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_pipeline()

    def test_misheard_greeting_does_not_become_a_second_spelling(self):
        known = set()
        self.p.normalize_names("Junko Mori speaking.", known)
        self.assertEqual(self.p.normalize_names("Hi Junco.", known), "Hi Junko.")
        self.assertEqual(self.p.normalize_names("Thanks again, Junco.", known), "Thanks again, Junko.")
        self.assertEqual(known, {"Junko"})

    def test_lowercase_names_are_restored_but_ordinary_words_are_not(self):
        names = self.p.normalize_names
        self.assertEqual(names("That's great, junco", {"Junko", "Andrea"}), "That's great, Junko")
        self.assertEqual(names("we appreciate your business andrea", {"Andrea"}), "we appreciate your business Andrea")
        self.assertEqual(names("We will mark it.", {"Mark", "Will"}), "We will mark it.")
        self.assertEqual(names("Mail andrea@example.com or andrea.example.com", {"Andrea"}),
                         "Mail andrea@example.com or andrea.example.com")
        self.assertEqual(names("ask erik", {"Erik", "Eric"}), "ask erik")

    def test_unpunctuated_thanks_and_reply_are_separate_turns(self):
        text = ("That's great, junco i appreciate your help and we appreciate your business andrea "
                "it works both ways")
        parts = self.p.split_dialogue_units(text)
        self.assertEqual(parts, ["That's great, junco. i appreciate your help.",
                                 "and we appreciate your business andrea.", "it works both ways"])
        self.assertEqual(sum(len(part.split()) for part in parts), len(text.split()))
        self.assertEqual(self.p.sentence_case(parts[0]), "That's great, junco. I appreciate your help.")
        self.assertEqual(self.p.sentence_case("Use the i.e. form"), "Use the i.e. form")
        plain = "I appreciate the update and we can start tomorrow."
        self.assertEqual(self.p.split_dialogue_units(plain), [plain])

    def test_each_separated_turn_gets_its_own_speaker(self):
        text = "That's great, junco i appreciate your help and we appreciate your business andrea"
        words = [(i * .3, i * .3 + .25, " " + word, .9) for i, word in enumerate(text.split())]
        voices = mock.Mock(certainty="높음")
        voices.split.return_value = [words]
        voices.assign.side_effect = lambda start, end, part: "A" if part.startswith("and we") else "B"
        turns = list(self.p.dialogue_turns(text, words, voices, True))
        self.assertEqual([turn.speaker for turn in turns], ["B", "A"])
        self.assertAlmostEqual(turns[1].start, 7 * .3)

    def test_contrast_is_translated_in_two_parts(self):
        units = self.p.meaning_units
        self.assertEqual(units("I know there are usually 30 days, but we're having some cash flow problems."),
                         ["I know there are usually 30 days,", "but we're having some cash flow problems."])
        self.assertEqual(len(units("This is a little difficult, but I need an extension on the payment terms.")), 2)
        for whole in ("Sorry, but I can't do that today.",
                      "It is not only cheaper for us, but it is also much faster.",
                      "If the test fails again tomorrow, but we still have time, call me."):
            self.assertEqual(units(whole), [whole])
        backend = self.p.HyMT2Backend.__new__(self.p.HyMT2Backend)
        backend._translate_unit = mock.Mock(side_effect=["보통 30일인 것은 압니다.", "하지만 자금 사정이 어렵습니다."])
        self.assertEqual(backend.translate_final(
            "I know there are usually 30 days, but we're having some cash flow problems.", "en"),
            "보통 30일인 것은 압니다. 하지만 자금 사정이 어렵습니다.")
        self.assertEqual(backend._translate_unit.call_args_list[0].args[0], "I know there are usually 30 days.")

    def test_goodbye_does_not_need_the_model(self):
        backend = self.p.HyMT2Backend.__new__(self.p.HyMT2Backend)
        backend.model_version = "Hy-MT3"
        backend.translate = mock.Mock()
        self.assertEqual(backend.translate_final("Goodbye.", "en"), "안녕히 계세요.")
        backend.translate.assert_not_called()

    def test_phantom_you_is_dropped_without_losing_real_words(self):
        drop, line = self.p.drop_phantom_you, self.p.TimedTranscript()
        you = [(10.0, 10.3, " You", .7)]
        self.assertEqual(drop(you, line), [])
        self.assertEqual(drop([(10.0, 10.3, " You?", .7)], line), [(10.0, 10.3, " You?", .7)])
        line.committed = [(9.4, 9.8, " Thank", .9)]
        self.assertEqual(drop(you, line), you)
        line.committed = [(2.0, 2.4, " Goodbye.", .9)]
        self.assertEqual(drop(you, line), [])
        self.assertEqual(self.p._join_recognized_segments(
            [SimpleNamespace(text=" You", no_speech_prob=.7, avg_logprob=-.9)], "en", True), "")


if __name__ == "__main__":
    unittest.main()
