"""Regression tests for v0.13.2: caption loss, idle loopback, cleanup and UI recovery."""
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from test_quality_pipeline import load_pipeline
from test_transcript_files import load_app

ROOT = Path(__file__).resolve().parent.parent
FACT_ISSUES = {"숫자·주소·날짜", "단위", "이름·식별자", "부정 표현"}


class CaptionRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = load_pipeline()

    def issues(self, source, result):
        return set(self.pipeline.quality_check(source, result)["issues"]) & FACT_ISSUES

    def test_correct_captions_are_accepted(self):
        for source, result in (
            ("Let's meet in two weeks.", "2주 후에 만나요."),
            ("We need three more servers.", "서버 3대가 더 필요합니다."),
            ("The budget is 3 million dollars.", "예산은 300만 달러입니다."),
            ("Revenue was 150 million.", "매출은 1억 5천만이었습니다."),
            ("The deadline is May 5.", "마감일은 5월 5일입니다."),
            ("Due 2026-12-24.", "2026년 12월 24일까지입니다."),
            ("The meeting is at 3:30 PM.", "회의는 오후 3시 30분입니다."),
            ("It takes 1 hour.", "한 시간 걸립니다."),
            ("Give me half an hour.", "30분만 주세요."),
            ("It takes 30 to 60 days.", "30일에서 60일 걸립니다."),
            ("We hired twenty-five people.", "25명을 채용했습니다."),
            ("Keep 30% of 60 GB.", "60 GB의 30%를 유지하세요."),
            ("I can't wait to see you.", "빨리 만나고 싶어요."),
            ("Why don't we start now?", "지금 시작할까요?"),
            ("It's ready, isn't it?", "준비됐죠?"),
            ("I don't know.", "모르겠습니다."),
            ("Hi Tom, thanks for joining.", "안녕하세요 톰, 참석해 주셔서 감사합니다."),
        ):
            with self.subTest(source=source):
                self.assertEqual(self.issues(source, result), set())

    def test_wrong_captions_are_still_reported(self):
        for source, result in (
            ("Let's meet in two weeks.", "3주 후에 만나요."),
            ("The budget is 3 million dollars.", "예산은 3억 달러입니다."),
            ("Twenty-five days", "20일"),
            ("The deadline is May 5.", "마감일은 5월 6일입니다."),
            ("At 3:30 PM.", "3시 40분입니다."),
            ("Reduce from 60 to 30 days.", "30일에서 60일로 줄이세요."),
            ("I don't agree.", "동의합니다."),
            ("Do not enable ZPA.", "ZPA를 활성화하세요."),
            ("Restart ZCC.", "앱을 재시작하세요."),
            ("Port 443", "443일"),
        ):
            with self.subTest(source=source):
                self.assertTrue(self.issues(source, result))

    def test_suspicious_caption_keeps_its_korean(self):
        backend = self.pipeline.HyMT2Backend.__new__(self.pipeline.HyMT2Backend)
        backend.model_version = "Hy-MT2"
        backend.translate = mock.Mock(return_value="3일 기다리세요.")
        result = backend.translate_final("Wait 30 days.", "en")
        self.assertTrue(result.startswith("⚠ 원문 확인 ("))
        self.assertTrue(result.endswith(" · 3일 기다리세요."))

    def test_one_suspicious_unit_does_not_discard_the_others(self):
        backend = self.pipeline.HyMT2Backend.__new__(self.pipeline.HyMT2Backend)
        backend.model_version = "Hy-MT2"
        backend._translate_unit = mock.Mock(side_effect=["확인했습니다.", "⚠ 원문 확인 (단위) · 3일 걸립니다."])
        with mock.patch.object(self.pipeline, "meaning_units", return_value=["I checked.", "It takes 3 weeks."]):
            result = backend.translate_final("I checked. It takes 3 weeks.", "en")
        self.assertEqual(result, "⚠ 원문 확인 (단위) · 확인했습니다. 3일 걸립니다.")


class FakeLoopback:
    """Like WASAPI loopback: packets while playing, then nothing at all."""
    def __init__(self, np, seconds, resume=None):
        self.np, self.rate = np, 16000
        self.begin = time.monotonic()
        self.windows = [(0, seconds)] + ([resume] if resume else [])
        self.taken = 0

    def get_read_available(self):
        now = time.monotonic() - self.begin
        made = sum(max(0, min(now, b) - a) for a, b in self.windows)
        return max(0, int(made * self.rate) - self.taken)

    def read(self, frames, exception_on_overflow=False):
        while self.get_read_available() < frames:
            time.sleep(0.01)
        self.taken += frames
        return (self.np.ones(frames) * 3000).astype("int16").tobytes()

    def stop_stream(self):
        pass

    close = stop_stream


class IdleLoopback(unittest.TestCase):
    def run_session(self, stream, stop_after, *, lines=("hello.",), originals=None, **options):
        import importlib.util
        try:
            import numpy  # noqa: F401
            import scipy.signal  # noqa: F401
        except ImportError:
            self.skipTest("numpy and scipy are required")
        audio = mock.MagicMock(paInt16=8, paFloat32=1)
        spec = importlib.util.spec_from_file_location("idle_pipeline", ROOT / "streaming_pipeline.py")
        pipeline = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"pyaudiowpatch": audio}):
            spec.loader.exec_module(pipeline)
        stop, heard, statuses, results = threading.Event(), [], [], []

        class Model:
            def transcribe(self, samples, language=None, word_timestamps=False, **kwargs):
                heard.append(time.monotonic())
                end = len(samples) / 16000
                line = lines[min(len(heard), len(lines)) - 1]
                parts = line.split()
                step = min(0.25, (end - 0.05) / len(parts))
                words = [SimpleNamespace(word=" " + part, start=0.05 + i * step, end=0.05 + (i + 1) * step - 0.01,
                                         probability=0.95) for i, part in enumerate(parts)]
                return iter([SimpleNamespace(text=" " + line, words=words)]), SimpleNamespace(language="en")

        timer = threading.Timer(stop_after, stop.set)
        timer.start()
        with (mock.patch.object(pipeline, "resolve_capture_device", return_value={"name": "test"}),
              mock.patch.object(pipeline, "open_capture_stream", return_value=(stream, 16000, 1, 1600, 8))):
            pipeline.run_stream(("out", 0, True, "test"), 5, "en", Model(), lambda t, l: "안녕하세요.",
                                statuses.append, (originals if originals is not None else []).append, lambda o, t: results.append(t), stop,
                                quality_mode=True, quality_priority=True, korean_passthrough=True, **options)
        return heard, statuses, results, time.monotonic() - stream.begin

    def stream(self, *args):
        try:
            import numpy
        except ImportError:
            self.skipTest("numpy is required")
        return FakeLoopback(numpy, *args)

    def test_last_words_survive_stop_while_nothing_plays(self):
        _, statuses, results, elapsed = self.run_session(self.stream(1.0), 1.15)
        self.assertEqual(results, ["안녕하세요."])
        self.assertFalse([s for s in statuses if "응답이 늦어" in s])
        self.assertLess(elapsed, 3)

    def test_words_appear_before_playback_resumes(self):
        stream = self.stream(1.0, (4.0, 5.2))
        heard, statuses, results, _ = self.run_session(stream, 5.4)
        self.assertEqual(len(heard), 2)
        self.assertLess(heard[0] - stream.begin, 3)
        self.assertEqual(results, ["안녕하세요."] * 2)
        self.assertFalse([s for s in statuses if "누락 감지" in s])

    def test_a_short_pause_inside_a_sentence_does_not_split_it(self):
        lines, originals = ("Let me check with the", "warehouse first."), []
        heard, _, results, _ = self.run_session(self.stream(1.5, (2.1, 3.4)), 4.6, lines=lines, originals=originals)
        self.assertEqual(len(heard), 2)
        self.assertEqual([str(text) for text in originals], ["Let me check with the warehouse first."])
        self.assertEqual(len(results), 1)

    def test_an_open_sentence_is_shown_when_nothing_follows(self):
        originals = []
        self.run_session(self.stream(1.5), 4.0, lines=("Let me check with the",), originals=originals)
        self.assertEqual([str(text) for text in originals], ["Let me check with the"])


class ServerLifetime(unittest.TestCase):
    CHILD = """
        import subprocess, sys, threading, time
        from unittest import mock
        sys.path.insert(0, sys.argv[1])
        for name in ("numpy", "scipy", "scipy.signal", "pyaudiowpatch"):
            sys.modules[name] = mock.MagicMock()
        import streaming_pipeline as pipeline
        def work():
            process = pipeline._launch_server([sys.executable, "-c", "import time; time.sleep(60)"])
            print(process.pid, flush=True)
            time.sleep(60)
        threading.Thread(target=work, daemon=True).start()
        time.sleep(float(sys.argv[2]))
    """

    @staticmethod
    def alive(pid):
        if os.name == "nt":
            listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
            return str(pid) in listed.stdout
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    def assert_server_ends(self, seconds, kill):
        parent = subprocess.Popen([sys.executable, "-c", textwrap.dedent(self.CHILD), str(ROOT), str(seconds)],
                                  stdout=subprocess.PIPE, text=True)
        try:
            pid = int(parent.stdout.readline())
            if kill:
                time.sleep(0.5)
                parent.kill()
            parent.wait(timeout=20)
        finally:
            parent.stdout.close()
            if parent.poll() is None:
                parent.kill()
        deadline = time.monotonic() + 5
        while self.alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(self.alive(pid))

    def test_server_ends_when_the_app_exits_during_translation(self):
        self.assert_server_ends(2, kill=False)

    @unittest.skipUnless(os.name == "nt", "Windows job objects")
    def test_server_ends_when_the_app_is_killed(self):
        self.assert_server_ends(60, kill=True)


class UiRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_app()

    def app(self):
        app = self.module.App.__new__(self.module.App)
        for name in ("root", "status", "conversation", "start_btn", "stop_btn", "profile_combo",
                     "set_live_indicator", "_show_translation_preview", "show_waiting_state",
                     "final_update", "_start_ai_summary"):
            setattr(app, name, mock.MagicMock())
        app.conversation.queued = {}
        app.events = queue.Queue()
        app.running = app.user_stopped = True
        app.summary_running = False
        app.session_failure = app.session_notice = ""
        app.session_record_path = None
        app.stop_signal = threading.Event()
        app.start_refinement = mock.Mock(return_value=True)
        return app

    def test_partial_loss_does_not_cancel_the_final_translation(self):
        app = self.app()
        app.events.put(("partial_loss", "일부 누락 · 음성 1개 · 번역 0개"))
        app.events.put(("ended", "diagnostics"))
        app.consume()
        app.start_refinement.assert_called_once_with()
        self.assertEqual(app.session_failure, "")
        app.conversation.pending.configure.assert_called_with(text="일부 누락 · 음성 1개 · 번역 0개")

    def test_one_failed_update_does_not_stop_the_captions(self):
        app = self.app()
        app.conversation.stage.side_effect = [RuntimeError("broken"), None]
        app.conversation.draft_ko = ""
        app.overlay_text = mock.MagicMock()
        app.events.put(("stage", ("partial", "first")))
        app.events.put(("stage", ("partial", "second")))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(self.module, "APP_DIR", Path(folder)):
            app.consume()
            self.assertIn("broken", (Path(folder) / "ui_errors.log").read_text(encoding="utf-8"))
        self.assertEqual(app.conversation.stage.call_count, 2)
        app.root.after.assert_called_once_with(100, app.consume)

    def test_failed_ending_releases_the_start_button(self):
        app = self.app()
        app.start_refinement.side_effect = OSError("disk")
        app.events.put(("ended", "diagnostics"))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(self.module, "APP_DIR", Path(folder)):
            app.consume()
        self.assertFalse(app.running)
        app.start_btn.config.assert_called_with(state="normal")


if __name__ == "__main__":
    unittest.main()
