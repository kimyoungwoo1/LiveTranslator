"""Audio-clock regression tests. Decoder results are fixtures, not real inference."""
import unittest
from types import SimpleNamespace
from unittest import mock
from test_quality_pipeline import load_pipeline

def w(start, end, text, confidence=.9):
    return (start, end, text, confidence)

class TimedPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = load_pipeline()

    def test_same_time_different_word_does_not_duplicate(self):
        clock = self.p.TimedTranscript()
        first = [w(0, .3, "Please"), w(.4,.7,"review"),
                 w(3.7,4.0,"the"), w(4.05,4.5,"certificate")]
        output = clock.accept(first, 0, 5)
        self.assertEqual(self.p._timed_text(output), "Please review the")
        second = [w(3.73,4.02,"the"), w(4.08,4.5,"certification", .35),
                  w(5.1,5.4,"today.")]
        output += clock.accept(second, 3, 8, final=True)
        self.assertEqual(self.p._timed_text(output), "Please review the certificate today.")

    def test_uncommitted_tail_is_replaced_using_observed_overlap(self):
        clock = self.p.TimedTranscript()
        output = clock.accept([w(.1,.3,"We"), w(.3,.6,"must"),
            w(4.0,4.25,"not",.3), w(4.3,4.8,"deploy",.3)], 0, 5)
        output += clock.accept([w(4.0,4.25,"now"), w(4.3,4.8,"deploy"),
            w(5.05,5.5,"the"), w(5.6,5.9,"update.")], 3, 7, final=True)
        self.assertEqual(self.p._timed_text(output), "We must now deploy the update.")

    def test_genuine_repeated_words_at_distinct_times_survive(self):
        clock = self.p.TimedTranscript()
        output = clock.accept([w(3.1,3.4,"Yes.")], 0, 5)
        output += clock.accept([w(3.1,3.4,"Yes."), w(5.2,5.5,"Yes.")], 3, 7, final=True)
        self.assertEqual(self.p._timed_text(output), "Yes. Yes.")

    def test_flush_only_once(self):
        clock = self.p.TimedTranscript()
        self.assertEqual(clock.accept([w(4.4,4.9,"stop.")],0,5), [])
        self.assertEqual(self.p._timed_text(clock.flush()), "stop.")
        self.assertEqual(clock.flush(), [])

    def test_no_invented_words_and_coarse_fallback(self):
        seg = SimpleNamespace(text="hello world", start=.1, end=.9, words=None)
        words, coarse = self.p.timed_words([seg], 10, 1.0)
        self.assertEqual(coarse, 1)
        self.assertEqual(words[0][:3], (10.1,10.9,"hello world"))
        silence = SimpleNamespace(text="you", start=0, end=.3, words=None,
                                  avg_logprob=-1.5, no_speech_prob=.9)
        self.assertEqual(self.p.timed_words([silence], 10, 1), ([],0))

    def test_sentence_only_finalizes_with_following_words_or_flush(self):
        buf = self.p.TimedSentenceBuffer(5)
        self.assertEqual(buf.add_words([w(0,.2,"Can"),w(.3,.4,"you"),w(.5,1,"check?")]), [])
        self.assertEqual(buf.add_words([w(2,2.3,"Sure.")]), [("Can you check?","en")])
        self.assertEqual(buf.add_words([],final=True), [("Sure.","en")])

    def test_timed_retry_is_optional_and_failure_safe(self):
        seg = SimpleNamespace(text="the issue", words=[
            SimpleNamespace(start=0,end=.3,word="the",probability=.3),
            SimpleNamespace(start=.3,end=.7,word="issue",probability=.3)])
        model = mock.Mock()
        model.transcribe.side_effect = [(iter([seg]),None), RuntimeError("retry failed")]
        words, coarse, retried = self.p.decode_timed_window(model, [0]*16000, 0,
            retry_allowed=lambda: True)
        self.assertTrue(retried)
        self.assertEqual(self.p._timed_text(words), "the issue")
        self.assertEqual(model.transcribe.call_count, 2)
        self.assertTrue(model.transcribe.call_args_list[0].kwargs["word_timestamps"])
        self.assertFalse(model.transcribe.call_args_list[0].kwargs["without_timestamps"])

    def test_score_does_not_hide_omissions_or_duplicates(self):
        self.assertEqual(self.p.score_recognition("we will not deploy", "we will deploy")["wer"], .25)
        self.assertEqual(self.p.score_recognition("we deploy", "we we deploy")["wer"], .5)
        self.assertIsNone(self.p.score_recognition("", "anything"))

    def test_pause_policy_is_bounded(self):
        self.assertFalse(self.p.should_finalize_timed_audio(16000,10000,16000,5))
        self.assertTrue(self.p.should_finalize_timed_audio(48000,10000,16000,5))
        self.assertTrue(self.p.should_finalize_timed_audio(96000,0,16000,5))

    def test_context_only_in_optional_review(self):
        source = "Can you do it?"
        prior = "The test is on server Alpha."
        self.assertNotIn(prior, self.p._build_hym3_prompt(source,"en",previous_source=prior))
        prompt = self.p._build_hym3_prompt(source,"en",profile="review",previous_source=prior)
        self.assertIn(prior, prompt)
        self.assertTrue(prompt.endswith(source))

if __name__ == "__main__":
    unittest.main()
