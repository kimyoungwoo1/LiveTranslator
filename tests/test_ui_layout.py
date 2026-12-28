"""Validate the redesigned Tkinter dashboard without requiring Windows GUI display."""
import ast
import os
import sys
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC = (ROOT / "app_core.py").read_text(encoding="utf-8")
TREE = ast.parse(SRC, filename=str(ROOT / "app_core.py"))


def app_method(method):
    cls = next(node for node in TREE.body
               if isinstance(node, ast.ClassDef) and node.name == "App")
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name == method)


class DashboardTests(unittest.TestCase):
    def test_ui_keeps_core_actions_and_explicit_exit(self):
        ui = ast.get_source_segment(SRC, app_method("build_ui"))
        for item in (
            'text="프로그램 종료", command=self.close',
            'text="▶  번역 시작", command=self.start',
            'text="■  중지", command=self.stop',
            'text="자막 지우기", command=self.clear_output',
            'text="소리 찾기", command=self.scan_audio',
            'text="업데이트 확인", command=self.check_update',
            'command=self.diagnose_models',
            'command=self.configure_google_key',
            'self.remember_selected_device',
            'self.install_pack("en")',
            'self.install_pack("ja")',
        ):
            with self.subTest(item=item):
                self.assertIn(item, ui)

    def test_footer_is_reserved_before_expanding_transcripts(self):
        ui = ast.get_source_segment(SRC, app_method("build_ui"))
        self.assertLess(ui.index('footer.pack(side="bottom", fill="x")'),
                        ui.index('views.pack(fill="both", expand=True'))
        self.assertIn('min(1050, screen_h - 105)', ui)
        self.assertIn('height=9, wrap="word"', ui)

    def test_hymt_is_recommended_first_and_argos_not_mislabeled(self):
        ui = ast.get_source_segment(SRC, app_method("build_ui"))
        self.assertLess(ui.index('text="Hy-MT · 오프라인'),
                        ui.index('text="Google Cloud · 온라인'))
        self.assertLess(ui.index('text="Google Cloud · 온라인'),
                        ui.index('text="Argos · 경량 오프라인'))
        self.assertNotIn('Argos 고품질', ui)
        self.assertIn('self.engine_tools_frame = tools', ui)
        initial = ast.get_source_segment(SRC, app_method("__init__"))
        self.assertIn('self.settings.get("engine", "hymt")', initial)

    def test_automatic_speech_recognition_default_and_advanced_override(self):
        init = ast.get_source_segment(SRC, app_method("__init__"))
        ui = ast.get_source_segment(SRC, app_method("build_ui"))
        start = ast.get_source_segment(SRC, app_method("start"))
        persist = ast.get_source_segment(SRC, app_method("persist"))
        resolve = app_method("_effective_asr_model")
        self.assertIn('self.settings.get("asr_mode", "auto")', init)
        self.assertIn('음성 인식 · 자동 최적화', ui)
        self.assertIn('asr_row = ttk.Frame(tools', ui)
        self.assertIn('values=["auto", "base", "small", "tiny", "medium"]', ui)
        self.assertNotIn('text="Whisper 모델"', ui)
        self.assertNotIn('text="인식 간격"', ui)
        self.assertIn('self._recognition_options()', start)
        self.assertIn('"asr_mode": self.model.get()', persist)
        body = ast.get_source_segment(SRC, resolve)
        self.assertIn('else "base"', body)

    def test_model_loading_status_is_not_silent_and_marks_completion(self):
        worker = ast.get_source_segment(SRC, app_method("capture_and_translate"))
        ui = (ast.get_source_segment(SRC, app_method("handle_event"))
              + ast.get_source_segment(SRC, app_method("show_waiting_state")))
        self.assertIn('("model_loading", (model_name, path == model_name))', worker)
        self.assertIn('("model_loaded", model_name)', worker)
        self.assertIn('elif kind == "model_loading":', ui)
        self.assertIn('elif kind == "model_loaded":', ui)
        self.assertIn('seconds_waiting = int(time.monotonic() - started)', ui)
        self.assertIn('최초 다운로드', ui)
        self.assertIn('self._model_loading_started = None', ui)

    def test_running_translation_reclaims_height_for_two_subtitle_panes(self):
        ui = ast.get_source_segment(SRC, app_method("build_ui"))
        start = ast.get_source_segment(SRC, app_method("start"))
        collapse = ast.get_source_segment(SRC, app_method("_set_setup_collapsed"))
        resize = ast.get_source_segment(SRC, app_method("_on_transcript_resize"))
        balance = ast.get_source_segment(SRC, app_method("_balance_transcript_panes"))
        self.assertIn('tabs = ttk.Notebook(win)', ui)
        self.assertIn('self.settings_layer = tk.Frame(self.root', ui)
        self.assertIn('self.root.bind("<Escape>"', ui)
        self.assertIn('command=self.toggle_setup_panels', ui)
        self.assertIn('self.transcript_splitter = transcript', ui)
        self.assertIn('transcript.bind("<Configure>", self._on_transcript_resize)', ui)
        self.assertIn('self._set_setup_collapsed(True)', start)
        self.assertIn('self.settings_layer.place_forget()', collapse)
        self.assertIn('self.settings_layer.lift()', collapse)
        self.assertIn('splitter.sashpos(0, height // 2)', resize)
        self.assertIn('splitter.sashpos(0, height // 2)', balance)

    def test_preview_is_replaced_and_only_final_results_are_saved(self):
        import types
        method = app_method("_show_translation_preview")
        module = ast.Module(body=[method], type_ignores=[])
        namespace = {}
        exec(compile(module, "<preview>", "exec"), namespace)
        app = types.SimpleNamespace(translated=mock.Mock(), overlay_text=mock.Mock(),
                                    _last_confirmed_overlay="확정")
        app.translated.tag_ranges.return_value = ("2.0", "3.0")
        namespace["_show_translation_preview"](app, "새 초안")
        app.translated.delete.assert_called_once_with("2.0", "3.0")
        app.translated.insert.assert_called_once_with(
            "end", "[임시] 새 초안\n", ("draft_translation",))
        app.translated.insert.reset_mock()
        namespace["_show_translation_preview"](app, "")
        app.translated.insert.assert_not_called()
        app.overlay_text.config.assert_called_with(text="확정")
        consume = ast.get_source_segment(SRC, app_method("handle_event"))
        preview_branch = consume.split('elif kind == "preview":', 1)[1].split(
            'elif kind == "result":', 1)[0]
        self.assertNotIn("save_transcript", preview_branch)
        self.assertIn('self._show_translation_preview("")', consume)
        self.assertIn('self.save_transcript(original, translated)', consume)

    def test_both_transcript_boxes_and_overlay_are_preserved(self):
        ui = ast.get_source_segment(SRC, app_method("build_ui"))
        self.assertIn('transcript_pane("원문', ui)
        self.assertIn('transcript_pane("한국어 번역', ui)
        self.assertIn('orig_pane, self.original = transcript_pane', ui)
        self.assertIn('ko_pane, self.translated = transcript_pane', ui)
        self.assertIn('transcript.add(orig_pane, weight=1)', ui)
        self.assertIn('transcript.add(ko_pane, weight=1)', ui)
        self.assertIn('self.overlay_text = tk.Label(', ui)

    def test_exit_confirms_active_translation_and_signals_stop(self):
        method = ast.get_source_segment(SRC, app_method("close"))
        self.assertIn("if self.running and not messagebox.askyesno", method)
        self.assertIn("self.stop_signal.set()", method)
        self.assertIn("self.root.destroy()", method)

    def test_status_indicator_is_refreshed_on_start_stop_end(self):
        for method in ("start", "stop", "handle_event"):
            code = ast.get_source_segment(SRC, app_method(method))
            self.assertIn("self.set_live_indicator(", code)

    def test_oriented_widgets_use_builtin_ttk_layouts(self):
        """Regression: custom scrollbar styles cause missing Vertical.* layouts."""
        ui = ast.get_source_segment(SRC, app_method("build_ui"))
        self.assertIn('ttk.Scrollbar(text_row, orient="vertical"', ui)
        self.assertIn('ttk.Panedwindow(views, orient="vertical")', ui)
        self.assertIn('ttk.Progressbar(meter, variable=self.audio_meter', ui)
        for broken_style in (
            'style="LT.TScrollbar"',
            'style="LT.Horizontal.TProgressbar"',
            'style="LT.TPanedwindow"',
        ):
            self.assertNotIn(broken_style, ui)

    @unittest.skipUnless(os.name == "nt", "Real Tk widget smoke test runs on Windows")
    def test_windows_real_tk_window_opens_without_scrollbar_tclerror(self):
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Windows runner has no interactive desktop: {exc}")
        root.withdraw()
        try:
            with mock.patch.dict(sys.modules, {
                "numpy": mock.MagicMock(),
                "scipy": mock.MagicMock(),
                "scipy.signal": mock.MagicMock(),
                "pyaudiowpatch": mock.MagicMock(),
            }):
                import app_core
            with mock.patch.object(app_core.App, "refresh"):
                app = app_core.App(root)
                root.update_idletasks()
            self.assertIsNotNone(app.original)
            self.assertIsNotNone(app.translated)
            self.assertIsInstance(app.conversation, app_core.Conversation)
            self.assertEqual(len(app.transcript_splitter.master.tabs()), 2)
        finally:
            root.destroy()

    def test_no_new_gui_or_external_dependencies(self):
        ui = ast.get_source_segment(SRC, app_method("build_ui"))
        self.assertIn('style.theme_use("clam")', ui)
        self.assertNotIn("customtkinter", SRC)
        self.assertNotIn("PySide", SRC)


if __name__ == "__main__":
    unittest.main()
