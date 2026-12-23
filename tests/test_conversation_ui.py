"""Exercise real Tk widgets on Windows; stub only audio imports."""
# Keep ctypes pointer types stable when temporary audio imports are restored.
import ctypes
from ctypes import wintypes
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


@unittest.skipUnless(sys.platform == "win32", "Windows Tk integration")
class ConversationUI(unittest.TestCase):
    def test_chat(self):
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        path = Path(__file__).resolve().parents[1] / "app_core.py"
        spec = importlib.util.spec_from_file_location("chat_test", path)
        app = importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory() as tmp:
            mocks = {k:MagicMock() for k in ("pyaudiowpatch","numpy","scipy","scipy.signal","updater")}
            mocks["updater"].APP_DIR = Path(tmp)
            with patch.dict(sys.modules, mocks):
                spec.loader.exec_module(app)
            chat = app.Conversation(root, {"card":"#121212", "text":"#ffffff"})
            class Turn(str):
                speaker, start, end = "A", 10, 11
            chat.append(Turn("Junko Mori speaking."), "모리 준코입니다.")
            Turn.start = 12
            chat.append(Turn("Hello."), "안녕하세요.")
            Turn.speaker = "B"
            chat.append(Turn("It's Andrea here."), "⚠ 원문 확인 (이름) · 안드레아입니다.")
            self.assertEqual(chat.names, {"A":"Junko Mori","B":"Andrea"})
            self.assertEqual(chat.box.get("1.0","end").count("화자 A"), 1)
            chat.filter.set("화자 B")
            self.assertEqual(chat.visible, 1)
            with patch.object(app.simpledialog, "askstring", return_value="고객"):
                chat.rename()
            chat.show_all()
            chat.query.set("고객")
            shown = chat.box.get("1.0","end")
            for part in ["고객","안드레아입니다.","⚠","00:12"]:
                self.assertIn(part,shown)
            self.assertNotIn("준코",shown)
            chat.reset()
            self.assertFalse(chat.rows)
            chat.sides.set(True)
            Turn.speaker = "A"
            Turn.start,Turn.end=0,1
            chat.append(Turn("Hello"),"안녕")
            Turn.speaker = "?"
            Turn.start,Turn.end=1,1.2
            chat.append(Turn("Well"),"글쎄")
            Turn.speaker = "A"
            Turn.start,Turn.end=1.3,2
            chat.append(Turn("Here"),"여기")
            self.assertEqual(chat.rows[1][0],"A")
            chat.merge("A","B")
            self.assertTrue(chat.box.tag_ranges("right"))
            chat.replace_row(1,"C","Okay.","네.")
            self.assertEqual(chat.rows[1][0],"C")
            chat.reconcile({"C":"B"},{})
            self.assertEqual(chat.rows[1][0],"C")
            owner = app.App.__new__(app.App)
            owner.session_record_path = Path(tmp)/"record.txt"
            owner.session_record_path.write_bytes(b"header\n")
            owner.session_ko_lines = []
            owner._saved_rows = {}
            owner.save_enabled = MagicMock()
            owner.save_enabled.get.return_value = True
            owner.overlay_text = MagicMock()
            owner.status = MagicMock()
            owner.conversation = chat
            chat.owner=owner
            owner.save_transcript("[B] Here","여기")
            chat.replace_row(2,"D","Next","다음")
            self.assertIn("화자 D",owner.session_record_path.read_text(encoding="utf8"))
            self.assertEqual(owner.session_ko_lines,["다음"])
            owner.session_record_path.write_bytes(b"manual")
            chat.replace_row(2,"E","More","더")
            self.assertEqual(owner.session_record_path.read_bytes(),b"manual")
            chat.reset()
            chat.append(Turn("ZPA가 연결됩니다."),"ZPA가 연결됩니다.")
            self.assertEqual(chat.box.get("1.0","end").count("ZPA가 연결됩니다."),1)
            block = owner.record_block("[12:34:56]","[화자 A] 맞습니다.","맞습니다.").decode()
            self.assertEqual(block.count("맞습니다."),1)
            self.assertIn("한국어 원문",block)
            chat.owner=None
            chat.reset()
            chat.stage("partial","I need")
            chat.stage("draft","필요해요")
            self.assertIn("임시 번역  필요해요", chat.box.get("1.0","end"))
            self.assertIn("인식 중",chat.box.get("1.0","end"))
            chat.stage("partial","")
            self.assertNotIn("필요해요",chat.box.get("1.0","end"))
            a,b=Turn("Yes."),Turn("Yes.")
            a.caption_id,b.caption_id=1,2
            chat.stage("queued",a)
            chat.stage("queued",b)
            self.assertEqual(chat.box.get("1.0","end").count("번역 중"),2)
            self.assertEqual(chat.rows,[])
            chat.append(a,"네.")
            self.assertEqual(chat.box.get("1.0","end").count("번역 중"),1)
            chat.append(b,"맞습니다.")
            chat.stage("partial","I need")
            chat.stage("draft","필요해요")
            chat.stage("draft","")
            chat.stage("partial","")
            c=Turn("I need help.")
            c.caption_id=3
            chat.stage("queued",c)
            self.assertIn("필요해요",chat.box.get("1.0","end"))
            chat.stage("progress",(3,"도움이 필요합니다"))
            self.assertIn("도움이 필요합니다",chat.box.get("1.0","end"))
            chat.append(c,"도와주세요.")
            self.assertNotIn("필요해요",chat.box.get("1.0","end"))
            shown=chat.box.get("1.0","end")
            self.assertNotIn("번역 중",shown)
            self.assertEqual(shown.count("Yes."),2)
            self.assertLess(shown.index("네."),shown.index("맞습니다."))

            chat.reset()
            Turn.speaker,Turn.start,Turn.end="?",1,2
            chat.append(Turn("Hello?"), "여보세요?")
            Turn.speaker,Turn.start,Turn.end="A",2,3
            chat.append(Turn("Junko Mori speaking."), "모리 준코입니다.")
            self.assertEqual(chat.rows[0][0],"A")
            self.assertNotIn("문맥 추정", chat.box.get("1.0","end"))
            chat.details.set(True)
            chat.toggle_original()
            self.assertNotIn("Hello?",chat.box.get("1.0","end"))
            self.assertIn("여보세요?",chat.box.get("1.0","end"))
            self.assertIn("문맥 추정",chat.box.get("1.0","end"))
            chat.append(Turn("This recording is from the British Council."),"안내입니다.")
            self.assertEqual(chat.rows[-1][0],"N")
            self.assertIn("내레이션",chat.box.get("1.0","end"))
            real_consume = app.App.consume
            with patch.object(app.App, "refresh"), patch.object(app.App, "consume"), patch.object(app.App, "load_settings", return_value={}):
                dashboard = app.App(root)
                root.deiconify()
                root.update()
                dashboard.setup_toggle_btn.invoke()
                root.update()
                layer = dashboard.settings_layer
                self.assertIs(layer.winfo_toplevel(), root)
                self.assertTrue(layer.winfo_ismapped())
                self.assertLess(layer.winfo_width(), root.winfo_width())
                dashboard.settings_tabs.select(2)
                root.geometry("920x700")
                root.update()
                self.assertGreaterEqual(layer.winfo_x(), 0)
                self.assertLessEqual(layer.winfo_x()+layer.winfo_width(), root.winfo_width())
                dashboard.settings_tabs.focus_force()
                root.update()
                dashboard.settings_tabs.event_generate("<Escape>")
                root.update()
                self.assertFalse(layer.winfo_ismapped())
                dashboard.setup_toggle_btn.invoke()
                root.update()
                self.assertEqual(dashboard.settings_tabs.index("current"), 2)

                dashboard.running = True
                dashboard.session_refine = True
                dashboard.session_engine = "hymt"
                dashboard.session_record_path = None
                dashboard.events.put(("error", "오디오 캡처 오류: disconnected"))
                dashboard.events.put(("ended","test"))
                with patch.object(dashboard,"start_refinement") as refine, patch.object(dashboard,"_start_ai_summary") as summary:
                    real_consume(dashboard)
                    refine.assert_not_called()
                    summary.assert_not_called()
                    self.assertIn("disconnected",dashboard.status.get())
                    dashboard.session_failure = ""
                    self.assertTrue(dashboard.end_problem("test"))
                    dashboard.user_stopped = True
                    dashboard.conversation.queued[9] = c
                    self.assertTrue(dashboard.end_problem("test"))
                    dashboard.conversation.queued.clear()
                    self.assertFalse(dashboard.end_problem("test"))
