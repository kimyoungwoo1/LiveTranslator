"""Regression tests for v0.13.4: short requests with earlier turns, and open sentences."""
import unittest
from unittest import mock

from test_quality_pipeline import load_pipeline


class DialoguePrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_pipeline()

    def backend(self, *answers):
        backend = self.p.HyMT2Backend.__new__(self.p.HyMT2Backend)
        backend.model_version = "Hy-MT3"
        backend.translate = mock.Mock(side_effect=answers)
        return backend

    def test_request_is_short_and_source_comes_last(self):
        source = "I know there are usually 30 days but we're having some cash flow problems."
        history = "one\ntwo\nthree\nfour"
        prompt = self.p._build_dialogue_prompt(source, history)
        self.assertTrue(prompt.endswith(source))
        self.assertLess(len(prompt) - len(source), 420)
        self.assertIn("- two\n- three\n- four\n", prompt)
        self.assertNotIn("one", prompt)
        self.assertNotIn("背景信息", self.p._build_dialogue_prompt(source))

    def test_only_current_terms_and_user_terms_first(self):
        build = self.p._build_dialogue_prompt
        prompt = build("Hi Junko. It's about the invoice.", "Laura Bennett speaking.", terms={"invoice": "송장"})
        self.assertIn("invoice 翻译成 송장\n", prompt)
        self.assertNotIn("청구서", prompt)
        self.assertIn("Junko 翻译成 준코\n", prompt)
        self.assertNotIn("翻译成", build("Is there anything later?", "Hi Junko."))
        self.assertIn("-어요/-세요", build("Hello.", mode="일반 대화"))

    def test_earlier_turns_are_sent_with_the_sentence(self):
        backend = self.backend("제가 맡겠습니다.")
        self.assertEqual(backend.translate_final("I'll take those.", "en", previous_source="Who takes the calls?"),
                         "제가 맡겠습니다.")
        self.assertEqual(backend.translate.call_args.kwargs["previous_source"], "Who takes the calls?")

    def test_translated_history_is_requested_again_without_it(self):
        leaked = "창고에 확인해 보고 다시 전화드리겠습니다. 정말 죄송합니다. 걱정하지 마세요. 이런 일은 흔히 있는 일입니다."
        backend = self.backend(leaked, "정말 죄송합니다.")
        self.assertEqual(backend.translate_final("I'm really sorry about this.", "en", previous_source="Let me check."),
                         "정말 죄송합니다.")
        self.assertNotIn("previous_source", backend.translate.call_args.kwargs)

    def test_chinese_characters_never_reach_the_caption(self):
        backend = self.backend("네, 좋습니다. 确认하겠습니다.", "네, 确认하겠습니다.", "네, 확인하겠습니다.")
        self.assertEqual(backend.translate_final("Okay, I'll check.", "en", previous_source="Is it open?"),
                         "네, 확인하겠습니다.")
        self.assertEqual(backend.translate.call_args.kwargs["prompt_profile"], "review")
        self.assertFalse(self.p.foreign_script("We met 田中 today.", "오늘 田中 씨를 만났습니다."))

    def test_casual_endings_become_polite(self):
        polite = self.p.polite_endings
        self.assertEqual(polite("무슨 일이 있었어?"), "무슨 일이 있었어요?")
        self.assertEqual(polite("그렇게 하자. 바로 할게."), "그렇게 하죠. 바로 할게요.")
        self.assertEqual(polite("저는 괜찮아요. 그리고 당신은요?"), "저는 괜찮아요. 어떠세요?")
        self.assertEqual(polite("4일이야? 언제 온 거야?"), "4일인가요? 언제 온 건가요?")
        self.assertEqual(polite("감사합니다입니다. 확인하겠습니다습니다. 알려주세요입니다."), "감사합니다. 확인하겠습니다. 알려주세요.")
        self.assertEqual(polite("다시 연락드리다"), "다시 연락드리겠습니다")
        for same in ("감사합니다.", "그것은 문제입니다.", "이야기합니다.", "연락할게요.", "이름을 적자.", "문제가 있어서요.", "회의 참석자."):
            self.assertEqual(polite(same), same)

    def test_the_same_person_is_always_addressed_the_same_way(self):
        polish = self.p.business_polish
        self.assertEqual(polish("That's great, Junko.", "정말 좋네요, 준코."), "정말 좋네요, 준코님.")
        self.assertEqual(polish("Hi Junko. How are you?", "안녕하세요, 준코님. 어떻게 지내세요?"),
                         "안녕하세요, 준코님. 어떻게 지내세요?")
        self.assertEqual(polish("It's Andrea.", "안드레아입니다."), "안드레아입니다.")

    def test_shared_units_and_korean_day_words(self):
        issues = lambda a, b: self.p.quality_check(a, b)["issues"]
        source = "Two days, maybe three if the tests give us trouble."
        for good in ("이틀, 문제가 생기면 3일 정도입니다.", "이틀, 문제가 생기면 사흘 정도입니다.", "2일, 길면 3일입니다."):
            self.assertNotIn("단위", issues(source, good), good)
        self.assertIn("단위", issues("Please don't eat anything for two hours before.", "이틀 동안은 아무것도 먹지 마세요."))
        self.assertIn("단위", issues("It is about four days late.", "약 사흘 정도 늦습니다."))
        self.assertNotIn("단위", issues("It is about four days late.", "약 나흘 정도 늦습니다."))


class OpenSentences(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_pipeline()

    def test_open_ending_is_recognized(self):
        for text in ("Okay let me check with the warehouse and", "we should talk to the", "Well,", "I think it's"):
            self.assertTrue(self.p.unfinished_thought(text), text)
        for text in ("", "Yes", "I'll call you back.", "so the shipment from Busan", "Is it?", "창고에 the"):
            self.assertFalse(self.p.unfinished_thought(text), text)

    def test_held_words_join_the_next_window_or_are_released(self):
        words = lambda text, at: [(at + i * .3, at + i * .3 + .25, " " + w, .9) for i, w in enumerate(text.split())]
        line = self.p.TimedSentenceBuffer(5)
        self.assertEqual(line.add_words(words("let me check with the", 0)), [])
        self.assertEqual([t for t, _ in line.add_words(words("warehouse first.", 2.0), final=True)],
                         ["let me check with the warehouse first."])
        line.add_words(words("let me check with the", 10))
        self.assertEqual([t for t, _ in line.add_words([], final=True)], ["let me check with the"])


if __name__ == "__main__":
    unittest.main()
