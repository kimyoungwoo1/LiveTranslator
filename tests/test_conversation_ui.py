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
