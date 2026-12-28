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

    def test_names_and_addresses(self):
        known = {"Junko"}
        for text in ["That's great Junco, thanks.", "Thanks again Junco, can you help?"]:
            self.assertIn("Junko,", sp.normalize_names(text, known))
        self.assertIn("이름·식별자", sp.quality_check("Hold on Andrea, please.", "알레산드라, 잠시만요.")["issues"])
        self.assertEqual(sp.quality_check("Hold on Andrea, please.", "안드레아, 잠시만요.")["score"], 100)

    def test_integrity(self):
        for source, wrong in [
            ("Use 10.1.2.3:443.", "10.1.2.4:443을 사용하세요."),
            ("Wait 30 days.", "30시간 기다리세요."),
            ("On 2026-12-24", "2026-12-25에"),
            ("Do not enable ZPA.", "ZPA를 활성화하세요."),
            ("Keep 30% of 60 GB.", "60 GB의 40%를 유지하세요."),
        ]:
            with self.subTest(source=source):
                self.assertTrue(sp.checked_translation(source, wrong, {}).startswith("⚠"))
        self.assertEqual(sp.quality_check("Wait 30 days.", "30일 기다리세요.")["score"], 100)

    def test_polite(self):
        self.assertEqual(sp.polish_korean("", "확실하지 않아."), "확실하지 않습니다.")
        self.assertEqual(sp.polish_korean("", "자금 사정이 어려움이 해결됩니다."), "자금 문제가 해결됩니다.")
        self.assertEqual(sp.polish_korean("", "당신은 받으셨죠, 맞나요?"), "받으셨죠?")
        self.assertEqual(sp.polish_korean("extend the payment terms", "결제 조건을 연장합니다."), "결제 기한을 연장합니다.")

    def test_pause_and_restart(self):
        b = sp.TimedSentenceBuffer(4)
        self.assertEqual(b.add_words([(0,.2,"Yes,",.9),(.65,.9,"fine.",.9)], final=True),
                         [("Yes, fine.", "en")])
        self.assertEqual(b.add_words([(0,.4,"difficult.",.9),(.5,.9,"Difficult,",.8),(1,1.2,"but",.8)], final=True),
                         [("Difficult, but","en")])

    def test_review_recovery(self):
        b = sp.HyMT2Backend.__new__(sp.HyMT2Backend)
        b.model_version = "Hy-MT3"
        b.translate = Mock(side_effect=["30시간 기다리세요.", "30일 기다리세요."])
        self.assertEqual(b.translate_final("Wait 30 days.", "en", can_review=lambda: True), "30일 기다리세요.")
        self.assertEqual(b.translate.call_count, 2)
        b.translate = Mock(return_value="3일 기다리세요.")
        self.assertIn("원문 확인", b.translate_final("Wait 30 days.", "en"))
        self.assertEqual(b.translate.call_count, 1)

    def test_modes_and_history(self):
        history = ""
        for i in range(8):
            history = sp.context_tail(history, str(i))
        self.assertEqual(history.splitlines(), list("34567"))
        self.assertEqual(len({sp.meeting_prompt("Test", mode, {}) for mode in sp.MODES}), 3)
        self.assertNotIn("자금 사정이 어려움", sp._build_hym3_prompt("cash flow problems", "en"))

    def test_polarity_and_extra_unit(self):
        for source, result in [("Enable ZPA.", "ZPA를 비활성화하세요."),
                               ("Allow traffic.", "트래픽을 차단하세요."),
                               ("Open the app.", "앱을 열지 마세요."),
                               ("Port 443", "443일")]:
            self.assertTrue(sp.checked_translation(source, result, {}).startswith("⚠"))

    def test_review_context_and_trust(self):
        b = sp.HyMT2Backend.__new__(sp.HyMT2Backend)
        b.model_version = "Hy-MT3"
        b.translate = Mock(side_effect=["일반적으로 30일이 지나가는데도", "통상 30일입니다."])
        self.assertEqual(b.translate_final("Usually it is 30 days.", "en", can_review=lambda: True,
                                           previous_source="Terms"), "통상 30일입니다.")
        # The sentence is sent with its context; the second opinion goes without.
        self.assertEqual(b.translate.call_args_list[0].kwargs["previous_source"], "Terms")
        self.assertNotIn("previous_source", b.translate.call_args.kwargs)

class SpeakerTests(unittest.TestCase):
    def test_assignment_and_change(self):
        t = np.arange(16000)/16000
        low = np.sin(2*np.pi*125*t).astype(np.float32)
        high = np.sin(2*np.pi*245*t).astype(np.float32)
        v = sp.SessionVoices()
        v.feed(np.concatenate((low,np.zeros(3200),high)), 0)
        self.assertIsNone(v.signature(np.zeros(16000)))
        words = [(0,1,"Hello",.9),(1.2,2.2,"hi",.9)]
        turns = list(sp.dialogue_turns("Hello hi", words, v, True))
        self.assertEqual([(str(x),x.speaker,x.start) for x in turns], [("Hello","A",0),("hi","B",1.2)])
        v.feed(low*.3, 2.2)
        self.assertEqual(v.assign(2.2,3.2), "A")
        self.assertEqual(v.assign(0,.1), "?")
        self.assertFalse(sp.SessionVoices().centers)

    def test_capacity(self):
        v = sp.SessionVoices()
        v.centers = [(i, np.zeros(16)) for i in range(8)]
        with patch.object(v, "signature", return_value=(15, np.zeros(16))):
            self.assertEqual(v.assign(0,1), "?")

    def test_conversation(self):
        b = sp.TimedSentenceBuffer(4)
        words = [(0,1,'60',.9),(1,2,'days',.9),(2,3,"I'm",.9),(3,4,'not',.9),(4,5,'sure.',.9)]
        b.add_words(words[:2])
        items = b.add_words(words[2:], final=True)
        self.assertEqual(len(items),1)
        turns = list(sp.dialogue_turns(items[0][0], b.spans[0], sp.SessionVoices(), True))
        self.assertEqual(turns, ["60 days.", "I'm not sure."])
        self.assertEqual(turns[1].start, 2)
        self.assertEqual(sp.split_dialogue_units("I need a favor a favor."), ["I need a favor.", "a favor?"])
        self.assertIn("거래", sp.polite_reply("And we appreciate your business Andrea."))
        self.assertIn("배송 시", sp.polish_korean("They pay on delivery.", "선불 결제를 하십니다."))
        self.assertIn("30일", sp.checked_translation("60 days", "30일", {}))

class QualityTen(unittest.TestCase):
    def test_unsafe(self):
        for result in ["영어: I would like to offer you a position as [position] at our company.",
                       "[salary]", "This is a short sentence.", "안녕하세요 "*15]:
            self.assertTrue(sp.output_risk("English.", result))
        self.assertFalse(sp.output_risk("Use ZPA.", "ZPA를 사용하세요."))

    def test_retry(self):
        b = sp.HyMT2Backend.__new__(sp.HyMT2Backend)
        b.model_version = "Hy-MT3"
        b.translate = Mock(side_effect=["[salary]", "영어입니다."])
        self.assertEqual(b.translate_final("English.", "en", can_review=lambda:True), "영어입니다.")
        b.translate = Mock(return_value="안드레아, 할 수 있을지 확신이 서네요.")
        self.assertIn("서지 않습니다",b.translate_final("I'm not sure if I can do that Andrea.", "en"))
        b.translate = Mock(return_value="설치하세요.")
        self.assertTrue(b.translate_final("Do not install.", "en").endswith("Do not install."))

    def test_anchors_limit_and_merge(self):
        enc=Mock(return_value=np.array([1.,0.]))
        v=sp.SessionVoices(2,enc)
        self.assertEqual(v.assign(0,1,"Junko Mori speaking."),"A")
        enc.return_value=np.array([0.,1.])
        self.assertEqual(v.assign(2,3,"It's Andrea here."),"B")
        self.assertEqual(v.assign(4,5,"Junko Mori speaking."),"A")
        self.assertEqual(v.assign(5,6,"Next."),"B")
        self.assertEqual(len(v.centers),2)
        self.assertEqual(sp.normalize_names("Thanks again, Junco.",{"Junko"}),"Thanks again, Junko.")
        v.unresolved[(1,2)]=np.array([0.,1.])
        self.assertEqual(v.reconciliation()[1][(1,2)],"B")

    def test_silence_and_join(self):
        self.assertFalse(sp.clean_decode([(0,.3,"You",.3)],np.zeros(5000),0))
        b=sp.TimedSentenceBuffer(5)
        self.assertEqual(len(b.add_words([(0,.3,"little...",.8),(.35,.9,"difficult.",.9)],final=True)),1)
        self.assertEqual(b.add_words([(0,.3,"Yes.",.6),(.32,.5,"Yes,",.9),(.6,.9,"fine.",.9)],final=True),[("Yes, fine.","en")])

class KoreanPassthrough(unittest.TestCase):
    def test_code_switch(self):
        turn = sp.SpeechTurn("Can you check? ZPA 연결 확인해 주세요. Thanks.", "B", 1, 3, "높음")
        parts = list(sp.caption_parts(turn,"en",True))
        self.assertEqual(parts, [("Can you check?","en"),("ZPA 연결 확인해 주세요.","ko"),("Thanks.","en")])
        self.assertTrue(all(x.speaker=="B" and x.confidence=="높음" for x,_ in parts))
        self.assertEqual(list(sp.caption_parts(turn, "en",False)), [(turn,"en")])

    def test_korean_word_spacing(self):
        self.assertEqual(sp._timed_text([(0,.3," ZPA",1),(.3,.5,"가",1),(.5,.7," 연결",1),
                                        (.7,1,"됩니다.",1)]), "ZPA가 연결됩니다.")

    def test_live_queue(self):
        from types import SimpleNamespace as Obj
        import threading
        for timed in (True,False):
            with self.subTest(timed=timed):
                stop=threading.Event()
                languages=[]
                turns=iter(["Please check.", "ZPA가 연결됩니다.", "Thanks."])
                class Decoder:
                    def transcribe(self, audio, language, word_timestamps=False, **kw):
                        languages.append(language)
                        txt=next(turns)
                        word=Obj(word=txt, start=.05, end=.7, probability=.95)
                        return [Obj(text=txt,words=[word])],Obj(language="ko" if "연결" in txt else "en")
                stream=Mock()
                signals=iter([np.ones(12800,dtype='float32')*.05,np.zeros(8000,dtype='float32')]*3)
                def read(*args,**kw):
                    sig=next(signals)
                    if stream.read.call_count==6:
                        stop.set()
                    return sig
                stream.read.side_effect=read
                final=Mock(return_value="번역")
                basic=Mock(return_value="번역")
                events=[]
                errors=[]
                with patch.object(sp,"pyaudio",Mock()),patch.object(sp,"resolve_capture_device",return_value={"name":"test"}), \
                     patch.object(sp,"open_capture_stream",return_value=(stream,16000,1,1600,0)), \
                     patch.object(sp,"audio_to_mono",side_effect=lambda x,*a:x):
                    sp.run_stream(None,5,"en",Decoder(),basic,lambda _:None,lambda _:None,
                                  lambda x,y:events.append((x,y)),stop,quality_mode=timed,quality_priority=timed,
                                  korean_passthrough=True,translate_final=final if timed else None,emit_error=errors.append)
                self.assertEqual(errors,[])
                self.assertEqual(languages,[None,None,None])
                self.assertEqual(events,[("Please check.","번역"),("ZPA가 연결됩니다.","ZPA가 연결됩니다."),("Thanks.","번역")])
                self.assertEqual([call.args[0] for call in (final if timed else basic).call_args_list],["Please check.","Thanks."])

    def test_live_queue_with_timeout(self):
        from types import SimpleNamespace as Obj
        import threading
        for timed in (True,False):
            with self.subTest(timed=timed):
                stop=threading.Event()
                languages=[]
                turns=iter(["Please check.", "ZPA가 연결됩니다.", "Thanks."])
                class Decoder:
                    def transcribe(self, audio, language, word_timestamps=False, **kw):
                        languages.append(language)
                        txt=next(turns)
                        word=Obj(word=txt, start=.05, end=.7, probability=.95)
                        return [Obj(text=txt,words=[word])],Obj(language="ko" if "연결" in txt else "en")
                stream=Mock()
                signals=iter([np.ones(12800,dtype='float32')*.05,np.zeros(8000,dtype='float32')]*3)
                def read(*args,**kw):
                    sig=next(signals)
                    if stream.read.call_count==6:
                        stop.set()
                    return sig
                stream.read.side_effect=read
                final=Mock(side_effect=[TimeoutError("slow"),"번역"])
                basic=Mock(side_effect=[TimeoutError("slow"),"번역"])
                events=[]
                errors=[]
                with patch.object(sp,"pyaudio",Mock()),patch.object(sp,"resolve_capture_device",return_value={"name":"test"}), \
                     patch.object(sp,"open_capture_stream",return_value=(stream,16000,1,1600,0)), \
                     patch.object(sp,"audio_to_mono",side_effect=lambda x,*a:x):
                    sp.run_stream(None,5,"en",Decoder(),basic,lambda _:None,lambda _:None,
                                  lambda x,y:events.append((x,y)),stop,quality_mode=timed,quality_priority=timed,
                                  korean_passthrough=True,translate_final=final if timed else None,emit_error=errors.append)
                self.assertEqual(errors,[])
                self.assertEqual(languages,[None,None,None])
                self.assertEqual(events,[("Please check.","⚠ 원문 확인 (번역 실패 / TimeoutError) · Please check."),("ZPA가 연결됩니다.","ZPA가 연결됩니다."),("Thanks.","번역")])
                self.assertEqual([call.args[0] for call in (final if timed else basic).call_args_list],["Please check.","Thanks."])

class MeetingQuality(unittest.TestCase):
    def test_referents(self):
        history = sp.history_for_turn("I'll email you the order.\nThanks.","Sure.\nThanks.")
        self.assertIn("메일",sp.polite_reply("I'll keep an eye out for it.",history))
        self.assertEqual(sp.recent_subject("Check your email.\nI will send the report."),"보고서")
        self.assertEqual(sp.normalize_names("I promise this won't become the norm Junco.",{"Junko"}),
                         "I promise this won't become the norm Junko.")

    def test_payment_and_clauses(self):
        source = "This is difficult but I need an extension on the payment terms."
        self.assertIn("대금 지급 기한",sp.business_polish(source,"결제 조건에 연장이 필요합니다."))
        self.assertEqual(sp.business_polish("The payment terms changed.","결제 조건이 바뀌었습니다."),"결제 조건이 바뀌었습니다.")
        text = "I know there are usually 30 days but we're having some cash flow problems you'd really be helping us out if you could extend it to 60 days."
        parts = sp.meaning_units(text)
        self.assertEqual(len(parts),2)
        self.assertEqual(" ".join(parts),text)
        self.assertIn("60일로",sp.business_polish(parts[1],"60일까지 연장해 주세요."))

    def test_end_pass(self):
        import threading
        rows=[("A",0,2,"Hello.","안녕",""),("A",2,4,"How are you?","잘 지내요?",""),
              ("B",5,6,"네.","네.",""),("A",7,8,"Bye.","직접 수정","")]
        backend=Mock()
        backend.translate_final.return_value="안녕하세요. 잘 지내세요?"
        results=[]
        sp.finalize_dialogue(rows,{3},{2:"ko"},backend,threading.Event(),lambda *args:results.append(args))
        self.assertEqual([r[3] for r in results],["안녕하세요. 잘 지내세요?","네.","직접 수정"])
        backend.translate_final.assert_called_once()
        self.assertTrue(backend.translate_final.call_args.kwargs["final_pass"])
        self.assertEqual(backend.translate_final.call_args.args[0],"Hello. How are you?")

class LiveRegression(unittest.TestCase):
    def test_address_before_intro(self):
        self.assertEqual(sp.introduction("Junco, it's Andrea here from Red Band."), "Andrea")
        vectors = iter(np.eye(3))
        v = sp.SessionVoices(2, lambda clip:next(vectors))
        self.assertEqual(v.assign(0,.5,"Hello?"),"?")
        self.assertEqual(v.assign(1,2,"Welcome."),"A")
        self.assertEqual(v.assign(2,4,"Junko Mori speaking."),"B")
        self.assertEqual(v.assign(5,7,"Junco, it's Andrea here from Red Band."),"A")
        self.assertEqual(v.anchors,{"Junko Mori":"B","Andrea":"A"})

    def test_request_and_response(self):
        self.assertEqual(sp.split_dialogue_units("They pay on delivery I see."),["They pay on delivery","I see."])
        self.assertEqual(sp.split_dialogue_units("It works both ways thanks again Junco can you confirm?"),
                         ["It works both ways.","thanks again Junco.","can you confirm?"])
        buf=sp.TimedSentenceBuffer(5)
        self.assertEqual(len(buf.add_words([(0,.2,"This",.9),(.2,.4,"is",.9),(.4,.5,"a",.9),
            (.5,.8,"little",.9),(2,2.6,"difficult.",.9)],final=True)),1)

    def test_incremental_clause(self):
        backend=Mock()
        backend._translate_unit.side_effect=["현재 자금 사정이 어렵습니다.","60일로 연장해 주세요."]
        review=Mock()
        text="I know there are usually 30 days but we're having some cash flow problems you'd really be helping us out if you could extend it to 60 days."
        backend.user_terms={}
        result=sp.HyMT2Backend.translate_final(backend,text,"en",can_review=review)
        review.progress.assert_called_once_with("현재 자금 사정이 어렵습니다.")
        self.assertIn("60일",result)

class Session13(unittest.TestCase):
    def test_disfluencies_and_identifiers(self):
        bad = "This is a little, uh, d - but I need an extension on the payment terms"
        self.assertTrue(sp.speech_defects(bad)[0])
        self.assertEqual(sp.spoken_english(bad), "I need an extension on the payment terms")
        self.assertTrue(sp.speech_defects("promise this won't happen")[1])
        self.assertEqual(sp.spoken_english("Use ER and UDP 500."),"Use ER and UDP 500.")
        self.assertEqual(sp.sentence_case("can you confirm"), "Can you confirm?")

    def test_earlier_questions(self):
        groups=[{"text":"Is the Finance ZPA policy enabled?"}]+[{"text":"Okay."}]*7+[{"text":"Check the ZPA policy."}]
        self.assertEqual(list(sp.meeting_memory(groups))[-1],groups[0]["text"])
        self.assertEqual(sp.polite_reply("What do you need?","I need a favor."),"어떤 부탁이신가요?")
        self.assertIn("잘 받았습니다",sp.business_polish("Everything's fine with the order.", "주문은 모두 순조롭게 진행되고 있습니다.","Everything arrived okay?"))

    def test_tech_direction(self):
        self.assertIn("부정 표현",sp.quality_check("Block TCP 443.","TCP 443을 허용합니다.")["issues"])
        self.assertNotIn("부정 표현",sp.quality_check("Disable ZPA.","ZPA를 비활성화합니다.")["issues"])
        self.assertIn("Retain ZPA",sp.meeting_prompt("Check ZPA.","기술 회의",{}))

    def test_retry_fragment(self):
        words=[(0,.3,"uh,",.9),(.3,.6,"d -",.9),(.6,1,"but",.9)]
        good=[(0,.3,"a",.9),(.3,.6,"delay",.9),(.6,1,"but",.9)]
        with patch.object(sp,"recognize_window",return_value=([],None)), patch.object(sp,"timed_words",side_effect=[(words,False),(good,False)]), patch.object(sp,"clean_decode",side_effect=lambda w,*a:w):
            result=sp.decode_timed_window(None,np.ones(16000),0,retry_allowed=lambda:True)
        self.assertEqual(result,(good,False,True))

class Recovery131(unittest.TestCase):
    def test_review_timeout(self):
        backend=sp.HyMT2Backend.__new__(sp.HyMT2Backend)
        backend.model_version="Hy-MT3"
        backend.translate=Mock(side_effect=[TimeoutError(), "주문이 도착했습니다."])
        result=backend.translate_final("The order arrived.", "en",previous_source="What happened?")
        self.assertEqual(result,"주문이 도착했습니다.")
        self.assertEqual(backend.translate.call_count,2)
        self.assertIn("확신이 서지",backend.translate_final("I'm not sure if I can do that, Andrea.","en"))
        self.assertEqual(sp.introduction("Hi - Junco, it's Andrea here from Red Band."),"Andrea")
