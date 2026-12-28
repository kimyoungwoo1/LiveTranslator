"""LiveTranslator: Windows local audio-to-Korean subtitles (prototype)."""
import datetime
import math
import os
import re
from decimal import Decimal, InvalidOperation
import subprocess
import sys
import traceback
import ctypes
from ctypes import wintypes
from html import unescape
from tkinter import simpledialog
from urllib import error as urlerror
from urllib import request as urlrequest
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# Single high-quality offline Argos mode; no speed/balanced mode selection.
# Set these before argostranslate is imported in the translation worker.
os.environ["ARGOS_CHUNK_TYPE"] = "MINISBD"
os.environ["ARGOS_DEVICE_TYPE"] = "cpu"
os.environ["ARGOS_BEAM_SIZE"] = "4"
os.environ["ARGOS_COMPUTE_TYPE"] = "float32"
import json
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
import updater

import numpy as np
from scipy.signal import resample_poly
import pyaudiowpatch as pyaudio

APP_DIR = updater.APP_DIR
APP_DIR.mkdir(parents=True, exist_ok=True)
SETTINGS = APP_DIR / "settings.json"
TRANSCRIPTS = APP_DIR / "transcripts"
TRANSCRIPTS.mkdir(exist_ok=True)
HYM_DIR = APP_DIR / "hy_mt2"
HYM3_DIR = APP_DIR / "hy_mt3"


def hym_config(settings, version):
    return (HYM3_DIR, settings.get("hym3_server")) if version == "Hy-MT3" else (HYM_DIR, settings.get("hym_server"))


GOOGLE_KEY_FILE = APP_DIR / "google_api_key.dpapi"
GOOGLE_TRANSLATE_URL = "https://translation.googleapis.com/language/translate/v2"

class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi(data, decrypt=False):
    """Encrypt/decrypt bytes for the current Windows user, using Windows DPAPI."""
    if os.name != "nt":
        raise RuntimeError("Google API 키 보관은 Windows에서만 지원합니다.")
    dll = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    func = dll.CryptUnprotectData if decrypt else dll.CryptProtectData
    func.argtypes = [
        ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DataBlob)
    ]
    func.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    buffer = ctypes.create_string_buffer(data)
    input_blob = _DataBlob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    output_blob = _DataBlob()
    if not func(ctypes.byref(input_blob), None, None, None, None, 0, ctypes.byref(output_blob)):
        raise RuntimeError("Windows 사용자 계정 보안 저장소를 사용할 수 없습니다.")
    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        kernel.LocalFree(ctypes.cast(output_blob.pbData, ctypes.c_void_p))


def store_google_key(key):
    key = key.strip()
    if not key or len(key) > 512 or "\n" in key or "\r" in key:
        raise ValueError("유효한 Google Cloud Translation API 키를 입력하세요.")
    APP_DIR.mkdir(parents=True, exist_ok=True)
    temp = APP_DIR / "google_api_key.dpapi.tmp"
    try:
        temp.write_bytes(_dpapi(key.encode("utf-8")))
        temp.replace(GOOGLE_KEY_FILE)
    finally:
        temp.unlink(missing_ok=True)


def read_google_key():
    if not GOOGLE_KEY_FILE.is_file():
        return None
    return _dpapi(GOOGLE_KEY_FILE.read_bytes(), decrypt=True).decode("utf-8")


def google_translate_text(text, source_lang, api_key):
    """Send recognized TEXT only to official Google Cloud Translation Basic v2."""
    if not text.strip():
        return ""
    if not api_key:
        raise RuntimeError("Google API 키가 등록되어 있지 않습니다.")
    if len(text) > 10000:
        raise RuntimeError("Google 번역 요청이 너무 깁니다.")
    payload = {"q": text, "target": "ko", "format": "text"}
    if source_lang and source_lang != "auto":
        payload["source"] = source_lang
    req = urlrequest.Request(
        GOOGLE_TRANSLATE_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "X-goog-api-key": api_key,
            "User-Agent": "LiveTranslator/0.6"
        },
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=8) as response:
            result = json.loads(response.read(262144))
        translated = result["data"]["translations"][0]["translatedText"]
        if not isinstance(translated, str):
            raise ValueError("응답 형식 오류")
        return unescape(translated)
    except urlerror.HTTPError as exc:
        if exc.code == 400:
            raise RuntimeError("Google 번역 요청이 거부됐습니다. API 설정을 확인하세요.") from None
        if exc.code in (401, 403):
            raise RuntimeError("Google API 키 권한, 프로젝트 결제 또는 Translation API 활성화 상태를 확인하세요.") from None
        if exc.code == 429:
            raise RuntimeError("Google 번역 요청 한도에 도달했습니다. 사용량 제한을 확인하세요.") from None
        raise RuntimeError(f"Google 번역 서버 오류(HTTP {exc.code})") from None
    except (urlerror.URLError, TimeoutError):
        raise RuntimeError("Google 번역 네트워크 연결 실패 또는 8초 시간 초과") from None
    except (KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError("Google 번역 응답을 해석할 수 없습니다.") from None



# A narrow safety check for financial quantities. It does not attempt to
# translate sentences or infer amounts Whisper failed to recognize.
_SCALE = {"million": Decimal("1000000"), "billion": Decimal("1000000000"),
          "trillion": Decimal("1000000000000")}
_ENGLISH_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90
}
_SCALE_EXPR = re.compile(
    r"\b(?P<number>\d+(?:,\d{3})*(?:\.\d+)?|"
    + "|".join(_ENGLISH_NUMBERS.keys())
    + r")\s+(?P<scale>million|billion|trillion)\b", re.IGNORECASE
)
_KOREAN_SCALE = re.compile(r"(?<![\d.])(?P<n>\d+(?:\.\d+)?)\s*(?P<u>조|억|만)(?![\w])")


def _format_korean_large_number(english_number, scale):
    try:
        amount = Decimal(str(_ENGLISH_NUMBERS.get(
            english_number.lower(), english_number.replace(",", "")
        ))) * _SCALE[scale.lower()]
    except (InvalidOperation, ValueError, KeyError):
        return None
    for factor, suffix in (
        (Decimal("1000000000000"), "조"),
        (Decimal("100000000"), "억"),
        (Decimal("10000"), "만"),
    ):
        if amount >= factor and amount % factor == 0:
            number = amount / factor
            return f"{number:f}".rstrip("0").rstrip(".") + suffix if number != number.to_integral_value() else f"{int(number)}{suffix}"
    return None


def guard_argos_quantity(source, translated):
    """Fix only unambiguous single-scale numeric magnitude mistranslations.

    Example: 'nearly six billion euro' translated as '거의 6억 유로'
    -> '거의 60억 유로'. Skip compound amounts and multiple quantities,
    rather than risk silently fabricating the translated meaning.
    """
    expressions = list(_SCALE_EXPR.finditer(source))
    quantities = list(_KOREAN_SCALE.finditer(translated))
    if len(expressions) != 1 or len(quantities) != 1:
        return translated
    original = expressions[0]
    expected = _format_korean_large_number(
        original.group("number"), original.group("scale")
    )
    if not expected:
        return translated
    current = quantities[0]
    # A Korean result such as "2억 5천만" is a compound quantity.
    # Never replace only its first portion.
    after = translated[current.end():current.end() + 16]
    if re.match(r"\s*\d+\s*(?:천|백|십)?\s*(?:만|억)", after):
        return translated
    if current.group(0).replace(" ", "") == expected:
        return translated
    # Only change a single simple Korean scale amount.
    return translated[:current.start()] + expected + translated[current.end():]



def find_saved_device_index(devices, choice):
    """Look up a playback loopback or mic by its stable name, never by index."""
    if not isinstance(choice, dict) or not isinstance(choice.get("name"), str):
        return None
    if not isinstance(choice.get("loopback"), bool):
        return None
    return next(
        (idx for idx, dev in enumerate(devices)
         if len(dev) > 3
         and dev[3] == choice["name"]
         and dev[2] is choice["loopback"]),
        None,
    )


def find_strongest_audio(results, min_rms=0.001):
    """Select the strongest valid signal, not a silent or broken virtual device."""
    valid = [
        item for item in results
        if "error" not in item
        and not item.get("warning")
        and isinstance(item.get("rms"), (int, float))
        and math.isfinite(item["rms"])
        and item["rms"] >= min_rms
    ]
    return max(valid, key=lambda item: item["rms"], default=None)


class Conversation:
    """One local session. Speaker letters are stable even when names change."""
    palette = dict(zip("ABCDEFGH?", ("#82bcff", "#5ce1b5", "#ffc47d", "#d5a6ff",
                                      "#ff97b2", "#72dff3", "#d4e879", "#f3ad97", "#c0c9d8")))

    def __init__(self, parent, colors, owner=None):
        self.owner = owner
        settings = getattr(owner,"settings",{})
        self.limit = tk.StringVar(value=settings.get("speaker_limit","자동"))
        self.ai = tk.BooleanVar(value=settings.get("speaker_ai",True))
        self.sides = tk.BooleanVar(value=settings.get("speaker_sides",False))
        self.engine = tk.StringVar(value="AI 모델 설치 후 사용 가능" if not (APP_DIR/"voices"/"voxceleb_resnet34.onnx").exists() else "설치됨 · 녹음 시 확인")

        row = ttk.Frame(parent, style="LTCard.TFrame", padding=(8, 5))
        row.pack(fill="x")
        self.filter = tk.StringVar(value="전체")
        self.query = tk.StringVar()
        self.choices = ttk.Combobox(row, state="readonly", width=12, textvariable=self.filter)
        self.choices.pack(side="left")
        ttk.Button(row, text="이름 변경", command=self.rename, style="LT.TButton").pack(side="left", padx=6)
        ttk.Label(row, text="검색", style="LTCardMuted.TLabel").pack(side="left")
        ttk.Entry(row, textvariable=self.query, width=19).pack(side="left", padx=6)
        ttk.Button(row, text="전체 보기", command=self.show_all, style="LT.TButton").pack(side="left")
        ttk.Button(row,text="화자 관리",command=self.manage,style="LT.TButton").pack(side="left",padx=4)
        ttk.Checkbutton(row,text="좌우 배치",variable=self.sides,command=self.refresh).pack(side="left")
        self.original_visible = tk.BooleanVar(value=settings.get("show_source", True))
        self.details = tk.BooleanVar(value=False)
        options = ttk.Frame(parent, style="LTCard.TFrame", padding=(8, 2))
        options.pack(fill="x")
        ttk.Checkbutton(options,text="원문 표시 (Ctrl+O)",variable=self.original_visible,
                        command=self.refresh).pack(side="left")
        ttk.Checkbutton(options,text="화자 신뢰도",variable=self.details,
                        command=self.refresh).pack(side="left",padx=10)
        self.count = ttk.Label(row, style="LTCardMuted.TLabel")
        self.count.pack(side="right")
        self.pending = ttk.Label(parent, text="화자는 음성으로 추정합니다 · 영어 품질 우선 권장",
                                 style="LTCardMuted.TLabel", padding=(10, 4))
        self.pending.pack(side="bottom", fill="x")
        self.box = tk.Text(parent, wrap="word", height=7, bg=colors["card"], fg=colors["text"],
                           font=("Malgun Gothic", 12), padx=16, pady=8, bd=0, highlightthickness=0,
                           state="disabled", selectbackground="#315c9c")
        scroll = ttk.Scrollbar(parent, orient="vertical", command=self.box.yview)
        scroll.pack(side="right", fill="y")
        self.box.configure(yscrollcommand=scroll.set)
        self.box.pack(fill="both", expand=True)
        for key, color in self.palette.items():
            self.box.tag_configure(key, foreground=color, font=("Malgun Gothic", 10, "bold"),
                                   spacing1=9, spacing3=3)
        self.box.tag_configure("source", foreground="#b6c6dc", font=("Malgun Gothic", 10), spacing1=3)
        self.box.tag_configure("target", spacing3=6)
        self.box.tag_configure("warning", foreground="#ffc779", font=("Malgun Gothic", 10))
        self.box.tag_configure("right", background="#19394a", rmargin=12, justify="right", lmargin1=80, lmargin2=80)
        self.box.tag_configure("left", background="#1e304c", lmargin1=12, lmargin2=12, justify="left", rmargin=80)
        self.box.bind("<Double-Button-1>",self.edit)
        self.reset()
        self.filter.trace_add("write", self.refresh)
        self.query.trace_add("write", self.refresh)

    def reset(self):
        self.last_draft = None
        self.draft_ko = ""
        self.queued, self.partial, self.languages = {}, "", {}
        self.conf, self.fixed, self.alias = [], set(), {}
        self.rows, self.names, self.auto, self.seen = [], {}, set(), []
        self.choices.configure(values=["전체"])
        self.show_all()
        self.refresh()

    def toggle_original(self, event=None):
        self.original_visible.set(not self.original_visible.get())
        self.refresh()
        return "break"

    def show_all(self):
        self.query.set("")
        self.filter.set("전체")

    def label(self, key):
        if key == "N":
            return self.names.get(key, "내레이션 (추정)")
        base = "화자 " + key if key != "?" else "미확인"
        suffix = self.names.get(key, "")
        return base + (" · " + suffix + (" (추정)" if key in self.auto else "") if suffix else "")

    def rename(self):
        ids = [key for key in self.seen if key != "?"]
        if not ids:
            messagebox.showinfo("화자 이름", "화자가 감지되면 이름을 지정할 수 있습니다.")
            return
        key = self.filter.get()[-1]
        if key not in ids:
            key = simpledialog.askstring("화자 선택", "변경할 화자 문자 · " + ", ".join(ids),
                                         initialvalue=ids[-1], parent=self.box)
            if not key or key.strip().upper() not in ids:
                return
            key = key.strip().upper()
        name = simpledialog.askstring("화자 " + key, "표시 이름 (빈칸은 기본 이름)",
                                      initialvalue=self.names.get(key, ""), parent=self.box)
        if name is not None:
            self.names[key] = " ".join(name.split())[:32]
            self.auto.discard(key)
            self.changed()

    def changed(self):
        ids = sorted({r[0] for r in self.rows})
        self.seen = ids
        self.choices.configure(values=["전체"] + ["화자 "+k if k!="?" else "미확인 ?" for k in ids])
        if self.filter.get()[-1:] not in ids:
            self.filter.set("전체")
        self.refresh()
        if self.owner:
            self.owner.sync_dialogue()

    def merge(self, old, new):
        if old == new or old not in self.palette or new not in self.palette or "?" in (old,new):
            return
        if new in self.alias:
            return
        self.alias[old] = new
        for k,v in list(self.alias.items()):
            if v == old:
                self.alias[k] = new
        if old in self.names and new not in self.names:
            self.names[new] = self.names[old]
            if old in self.auto:
                self.auto.add(new)
        for i,row in enumerate(self.rows):
            if row[0] == old and i not in self.fixed:
                self.rows[i] = (new,*row[1:])
                self.conf[i] = "병합"
        self.changed()

    def reconcile(self, merges, updates):
        for old,new in sorted(merges.items(),reverse=True):
            if old not in self.alias and old not in self.names and old in self.seen:
                self.merge(old,self.alias.get(new,new))
        modified = False
        for i,row in enumerate(self.rows):
            key = updates.get(row[1:3])
            if key and row[0]=="?" and i not in self.fixed:
                self.rows[i] = (self.alias.get(key,key),*row[1:])
                self.conf[i] = "AI 재분류"
                modified = True
        if modified:
            self.changed()

    def resolve_neighbors(self):
        modified = False
        if len(self.rows) >= 2:
            prior, current = self.rows[-2:]
            i = len(self.rows)-2
            if (i not in self.fixed and prior[0]=="?" and current[0] not in ("?", "N")
                    and prior[2] is not None and current[1] is not None
                    and -.2 <= current[1]-prior[2] <= 1.8):
                greeting = re.fullmatch(r"(?i)(?:hello|hi|hey)(?:,? [a-z]+)?[?!.]?",prior[3])
                intro = self.conf[-1]=="자기소개" or re.search(r"(?i) speaking\b|^it's .+ here\b|^my name is ",current[3])
                thanks = re.fullmatch(r"(?i)thanks|thank you",prior[3].strip(".!"))
                follow = re.match(r"(?i)I(?:'ll| will| appreciate| can)\b",current[3])
                if (greeting and intro) or (thanks and follow):
                    self.rows[i] = (current[0],*prior[1:])
                    self.conf[i] = "문맥 추정"
                    modified = True
        for i in range(max(1,len(self.rows)-3),len(self.rows)-1):
            a,b,c = self.rows[i-1:i+2]
            if i in self.fixed or b[0] != "?" or a[0] == "?" or a[0] != c[0]:
                continue
            if None in (a[2],b[1],b[2],c[1]) or c[1]-a[2] > 2.3:
                continue
            # Do not assign a likely interjection to the person it answers.
            if a[3].endswith("?") or re.fullmatch(r"(?i)(yes|no|exactly|right|sure|okay|great)[!.]?", b[3]):
                continue
            self.rows[i] = (a[0], *b[1:])
            self.conf[i] = "문맥 추정"
            modified = True
        return modified

    def manage(self):
        win = tk.Toplevel(self.box)
        win.title("화자 관리")
        win.transient(self.box.winfo_toplevel())
        win.grab_set()
        panel = ttk.Frame(win, padding=18)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="다음 녹음에 적용 · 예상 화자 수 (상한)").pack(anchor="w")
        ttk.Combobox(panel, textvariable=self.limit, values=["자동"]+list("12345678"),
                     state="readonly").pack(anchor="w", pady=6)
        ttk.Checkbutton(panel, text="설치된 WeSpeaker 모델 사용", variable=self.ai).pack(anchor="w")
        ttk.Label(panel, textvariable=self.engine).pack(anchor="w")
        if self.owner:
            ttk.Button(panel, text="AI 모델 설치 / 검증 (약 26.5 MB)", command=self.owner.install_voice).pack(anchor="w", pady=6)
        ttk.Separator(panel).pack(fill="x", pady=10)
        ttk.Label(panel, text="현재 대화 · 화자 선택 후 이름 변경 또는 병합").pack(anchor="w")
        ids = [k for k in self.seen if k != "?" and k not in self.alias]
        for key in ids:
            ttk.Label(panel, text=self.label(key) + f"   {sum(r[0]==key for r in self.rows)}개").pack(anchor="w")
        row = ttk.Frame(panel)
        row.pack(anchor="w", pady=8)
        left = ttk.Combobox(row, values=ids, width=5, state="readonly")
        left.pack(side="left")
        if ids:
            left.current(0)
        def change_name():
            if left.get():
                self.filter.set("화자 "+left.get())
                self.rename()
        ttk.Button(row, text="이름 변경", command=change_name).pack(side="left")
        ttk.Label(row, text="   →   ").pack(side="left")
        right = ttk.Combobox(row, values=ids, width=5, state="readonly")
        right.pack(side="left")
        def combine():
            a,b = left.get(),right.get()
            if a and b and a!=b and messagebox.askyesno("화자 병합", f"화자 {a}를 {b}로 합칠까요? 직접 지정한 발화는 유지됩니다.", parent=win):
                self.merge(a,b)
                win.destroy()
        ttk.Button(row, text="병합", command=combine).pack(side="left")
        ttk.Label(panel, text="발화를 더블클릭하면 화자와 문장을 수정할 수 있습니다.").pack(anchor="w")
        ttk.Button(panel, text="닫기", command=win.destroy).pack(anchor="e", pady=8)

    def replace_row(self, i, key, source, target, warning=""):
        if key not in self.palette or not source.strip() or not target.strip():
            return
        before = self.rows[i]
        self.rows[i] = (key, before[1], before[2], source.strip(), target.strip(), warning)
        self.fixed.add(i)
        self.conf[i] = "직접 지정"
        self.changed()

    def edit(self, event):
        tags = self.box.tag_names(f"@{event.x},{event.y}")
        i = next((int(t[4:]) for t in tags if t.startswith("msg_")), None)
        if i is None:
            return
        record = self.rows[i]
        key,start,_,source,target,warning = record
        win = tk.Toplevel(self.box)
        win.title("발화 수정 · " + self.stamp(start))
        win.transient(self.box.winfo_toplevel())
        win.grab_set()
        who = ttk.Combobox(win, values=[k for k in self.palette if k not in self.alias],state="readonly")
        who.set(key)
        who.pack(anchor="w", padx=12, pady=8)
        def field(label, value):
            ttk.Label(win,text=label).pack(anchor="w",padx=12)
            widget = tk.Text(win,width=62,height=5,wrap="word")
            widget.insert("1.0", value)
            widget.pack(fill="both",expand=True,padx=12,pady=6)
            return widget
        src, dst = field("원문", source),field("번역",target)
        msg = tk.StringVar(value=warning)
        ttk.Label(win,textvariable=msg).pack(anchor="w",padx=12)
        def save():
            if i>=len(self.rows) or self.rows[i] is not record:
                messagebox.showwarning("변경 감지","발화가 변경되었습니다. 다시 열어 주세요.",parent=win)
                win.destroy()
                return
            x,y=src.get("1.0","end-1c").strip(),dst.get("1.0","end-1c").strip()
            if not x or not y:
                return
            self.replace_row(i,who.get(),x,y,msg.get() if y==target or msg.get().startswith("⚠") and y==x else "")
            win.destroy()
        if self.owner:
            ttk.Button(win,text="로컬 Hy-MT 재번역",command=lambda:self.owner.retry_line(
                src.get("1.0","end-1c").strip(),i,win,dst,msg)).pack(side="left",padx=12,pady=10)
        ttk.Button(win,text="저장",command=save).pack(side="right",padx=12,pady=10)
        return "break"

    def matches(self, row):
        key, _, _, source, target, _ = row
        selected = self.filter.get()
        needle = self.query.get().strip().casefold()
        return (selected == "전체" or selected.endswith(key)) and (
            not needle or needle in (self.label(key)+" "+source+" "+target).casefold())

    def clear_drafts(self):
        self.queued = {}
        self.last_draft = None
        self.partial = self.draft_ko = ""
        self.render_drafts()

    def stage(self, kind, value):
        if kind == "partial":
            if value:
                self.last_draft = None
            self.partial = value
            self.draft_ko = ""
        elif kind == "draft":
            if value == self.draft_ko:
                return
            self.draft_ko = value if self.partial else ""
            if self.draft_ko:
                self.last_draft = (self.partial, value)

        elif kind == "progress":
            key, ko = value
            if key in self.queued:
                self.queued[key].draft_ko = ko
        elif kind == "queued":
            if self.last_draft:
                prefix, ko = self.last_draft
                if (str(value).casefold().rstrip(".!?")+" ").startswith(prefix.casefold().rstrip(".!?")+" "):
                    value.draft_ko = ko
                self.last_draft = None
            self.queued[value.caption_id] = value
        elif kind == "dropped":
            self.queued.pop(value.caption_id, None)
        self.render_drafts()

    def remove_drafts(self):
        start = self.box.tag_ranges("pending_caption")
        if start:
            self.box.configure(state="normal")
            self.box.delete(start[0], "end-1c")
            self.box.configure(state="disabled")

    def render_drafts(self):
        follow = self.box.yview()[1] >= .98
        self.remove_drafts()
        self.box.configure(state="normal")
        for turn in self.queued.values():
            key = self.alias.get(turn.speaker, turn.speaker)
            if not self.matches((key,None,None,turn,"","")):
                continue
            self.box.insert("end", "●  "+self.label(key)+"    "+self.stamp(turn.start)+"   · 번역 중\n",
                            ("pending_caption",key))
            if self.original_visible.get() or getattr(turn,"source_lang","")=="ko":
                self.box.insert("end", str(turn)+"\n", ("pending_caption","source"))
            if getattr(turn,"draft_ko",""):
                self.box.insert("end", "임시 번역  "+turn.draft_ko+"\n", ("pending_caption","target"))
        if self.partial and self.matches(("?",None,None,self.partial,"","")):
            shown = self.partial if self.original_visible.get() or re.search("[가-힣]",self.partial) else "…"
            self.box.insert("end", "인식 중  "+shown+"\n", ("pending_caption","source"))
            if self.draft_ko and self.draft_ko != self.partial:
                self.box.insert("end", "임시 번역  "+self.draft_ko+"\n", ("pending_caption","target"))
        self.box.configure(state="disabled")
        if follow:
            self.box.see("end")

    def append(self, source, translation):
        self.queued.pop(getattr(source,"caption_id",None),None)
        self.remove_drafts()
        self.languages[len(self.rows)] = getattr(source,"source_lang","ko" if source==translation else "en")
        key = getattr(source, "speaker", "?")
        key = self.alias.get(key,key)
        start = getattr(source, "start", None)
        end = getattr(source, "end", start)
        prev = self.rows[-1] if self.rows else None
        near = prev and prev[2] is not None and start is not None and -.2 <= start-prev[2] <= 2
        inferred = None
        if re.match(r"(?i)^(?:this (?:recording|program|episode) (?:is from|was produced by)|you are listening to)\b",source) or (
                prev and prev[0]=="N" and start is not None and prev[2] is not None and 0 <= start-prev[2] <= 5
                and re.match(r"(?i)^(?:to find|visit |for more|www\.|to learn)",source)):
            key, inferred = "N", "안내 문구"
        elif key=="?" and near and prev[0] not in ("?","N") and re.fullmatch(r"(?i)(?:goodbye|bye|bye bye)[.!]?",source) and re.match(r"(?i)^(?:you too|same to you)\b",prev[3]):
            key, inferred = prev[0], "문맥 추정"
        if key not in self.seen:
            self.seen.append(key)
            self.choices.configure(values=["전체"] + ["화자 "+k if k != "?" else "미확인 ?" for k in sorted(self.seen)])
        intro_source = re.sub(r"^(Hi|Hello)\s*[-–—]\s*",r"\1 ",source)
        intro_source = re.sub(r"^(?:(?:Hi|Hello) )?[A-Z][a-z]+, (?=[Ii]t['’]s [A-Z][a-z]+ (?:here|from) )", "", intro_source)
        intro_source = re.sub(r"^[Ii]t['’]s ", "It's ", intro_source)
        intro = re.search(r"^(?:(?:Hi[,!]? |Hello[,!]? )?(?:My name is |This is |It's |I'm )([A-Z][a-z]+(?: [A-Z][a-z]+)?)(?= here| from|[.!]?$)|([A-Z][a-z]+(?: [A-Z][a-z]+)?) speaking\b)", intro_source)
        renamed = False
        if intro and key != "?":
            same = next((k for k,name in self.names.items() if name == (intro[1] or intro[2]) and k not in self.alias), None)
            if same and same != key and key not in self.names:
                self.merge(key,same)
                key = same
        if key != "?" and key not in self.names and intro:
            renamed = True
            self.names[key] = intro[1] or intro[2]
            self.auto.add(key)
            self.refresh()
        warning, sep, target = translation.partition(" · ")
        if not (sep and warning.startswith("⚠")):
            warning, target = "", translation
        row = (key, start, end, str(source), target, warning)
        self.rows.append(row)
        self.conf.append(inferred or getattr(source,"confidence","추정" if key!="?" else "미확인"))
        if self.resolve_neighbors() or renamed:
            self.changed()
        elif self.matches(row):
            at_bottom = self.box.yview()[1] >= .98
            self.box.configure(state="normal")
            self.draw(row,len(self.rows)-1)
            self.box.configure(state="disabled")
            if at_bottom:
                self.box.see("end")
        else:
            self.previous = None
        self.count.configure(text=f"{self.visible} / {len(self.rows)} 발화")
        self.render_drafts()
        self.pending.configure(text="더블클릭 · 화자/문장 수정 및 재번역")
        return self.label(key) + "  " + self.stamp(start), ("⚠ " if warning else "") + target

    @staticmethod
    def stamp(start):
        if start is None:
            return ""
        minutes, seconds = divmod(int(start), 60)
        return f"{minutes:02d}:{seconds:02d}"

    def draw(self, row, index):
        begin = self.box.index("end-1c")
        key, start, end, source, target, warning = row
        prev = self.previous
        detail = " · "+self.conf[index] if self.details.get() and self.conf[index]!="미확인" else ""
        if not (prev and key != "?" and prev[0] == key and start is not None
                and prev[2] is not None and -.2 <= start-prev[2] <= 4):
            self.box.insert("end", "●  " + self.label(key) + "    " + self.stamp(start) + detail + "\n", (key,))
        elif self.details.get():
            self.box.insert("end", self.stamp(start) + detail + "   ", ("source",))
        if source == target and re.search("[가-힣]",source):
            self.box.insert("end", "한국어 원문  ", ("source",))
        elif self.original_visible.get() or warning:
            self.box.insert("end", source+"\n", ("source",))
        if warning:
            self.box.insert("end", warning+"\n", ("warning",))
        self.box.insert("end", target+"\n", ("target",))
        self.box.tag_add(f"msg_{index}", begin, "end-1c")
        if self.sides.get() and key!="?":
            self.box.tag_add("right" if key in "BDFH" else "left",begin,"end-1c")
        self.previous = row
        self.visible += 1

    def refresh(self, *_):
        self.previous, self.visible = None, 0
        self.box.configure(state="normal")
        self.box.delete("1.0", "end")
        for i,row in enumerate(self.rows):
            if self.matches(row):
                self.draw(row,i)
            else:
                self.previous = None
        self.box.configure(state="disabled")
        self.box.see("end")
        self.count.configure(text=f"{self.visible} / {len(self.rows)} 발화")
        self.render_drafts()


class App:
    def __init__(self, root):
        self.root = root
        root.title(f"LiveTranslator v{updater.current_version()} - 실시간 한국어 자막")
        root.geometry("880x710")
        self.events = queue.Queue()
        self.user_stopped = False
        self.session_failure = ""
        self.session_notice = ""
        self.stop_signal = threading.Event()
        self.worker = None
        self._cached_model = None
        self._cached_model_key = None
        self._model_loading_started = None
        self._model_loading_name = None
        self._model_check_busy = False
        self._translation_compare_busy = False
        self._audio_scan_busy = False
        self._hym_install_busy = False
        self._hym_install_cancel = threading.Event()
        self._auto_start_pending = False
        self.running = False
        self.devices = []
        self.all_devices = []
        self.settings = self.load_settings()
        self.mode = tk.StringVar(value="output" if (self.settings.get("audio_device") or {}).get("loopback", True) else "input")
        self.device = tk.StringVar()
        self.refine = tk.BooleanVar(value=self.settings.get("refine",True))
        self.final_cancel = threading.Event()
        self.final_status, self.final_lines = "Hy-MT 회의 종료 후 화자별로 정리됩니다.", []
        self.keep_korean = tk.BooleanVar(value=self.settings.get("keep_korean", True))
        self.language = tk.StringVar(value=self.settings.get("language", "en"))
        # v0.6.37 migrates manual ASR selection to automatic, with an optional override.
        self.model = tk.StringVar(value=self.settings.get("asr_mode", "auto"))
        if self.model.get() not in ("auto", "base", "small", "tiny", "medium"):
            self.model.set("auto")
        self.seconds = tk.StringVar(value=str(self.settings.get("seconds", 3)))
        self.asr_profile = tk.StringVar(value=self.settings.get("asr_profile", "품질 우선"))
        if self.asr_profile.get() not in ("품질 우선", "실시간 우선"):
            self.asr_profile.set("품질 우선")
        self.save_enabled = tk.BooleanVar(value=self.settings.get("save", False))
        self.engine = tk.StringVar(value=self.settings.get("engine", "hymt"))
        self.hym_model = tk.StringVar(value=self.settings.get("hym_model", "Hy-MT2"))
        if self.hym_model.get() not in ("Hy-MT2", "Hy-MT3"):
            self.hym_model.set("Hy-MT2")
        self.overlay_enabled = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="장치를 선택하고 번역을 시작하세요.")
        self.audio_meter = tk.DoubleVar(value=0.0)
        self.audio_state = tk.StringVar(value="입력 신호: 번역 시작 후 확인")
        self.last_audio_meter_at = None
        self.capture_started_at = None
        self.last_original_at = None
        self.session_started_at = None
        self._saved_rows = {}
        self.session_record_path = None
        self.session_summary_path = None
        self.session_ko_lines = []
        self.summary_running = False
        self.session_engine = None
        self.session_language = None
        self.build_ui()
        self.refresh()
        self.root.after(100, self.consume)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def load_settings(self):
        try:
            return json.loads(SETTINGS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def persist(self):
        if hasattr(self,"conversation"):
            self.settings.update(show_source=self.conversation.original_visible.get(),speaker_limit=self.conversation.limit.get(), speaker_ai=self.conversation.ai.get(),
                                 speaker_sides=self.conversation.sides.get())
        SETTINGS.write_text(json.dumps({
            **{k:v for k,v in self.settings.items() if k in ("speaker_limit","speaker_ai","speaker_sides","show_source")},
            "meeting_mode": self.meeting_mode.get() if hasattr(self, "meeting_mode") else self.settings.get("meeting_mode", "비즈니스"),
            "user_terms": self.settings.get("user_terms", {}),
            "refine": self.refine.get() if hasattr(self,"refine") else True,
            "keep_korean": self.keep_korean.get() if hasattr(self,"keep_korean") else True,
            "language": self.language.get(), "model": self._recognition_options()[0],
            "asr_mode": self.model.get(),
            "asr_profile": self.asr_profile.get(),
            "seconds": self.seconds.get(), "save": self.save_enabled.get(),
            "engine": self.engine.get(),
            "audio_device": self.settings.get("audio_device"),
            "audio_devices_by_mode": self.settings.get("audio_devices_by_mode", {}),
            "hym_server": self.settings.get("hym_server"),
            "hym3_server": self.settings.get("hym3_server"),
            "hym_model": self._selected_hym_version(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def _selected_hym_version(self):
        model = getattr(self, "hym_model", None)
        return "Hy-MT3" if model is not None and model.get() == "Hy-MT3" else "Hy-MT2"

    def remember_selected_device(self, event=None):
        """Save a user-selected or confirmed audio source immediately."""
        if not self.devices or self.device_combo.current() < 0:
            return
        selected = self.devices[self.device_combo.current()]
        choice = {"name": selected[3], "loopback": bool(selected[2])}
        self.settings["audio_device"] = choice
        self.settings.setdefault("audio_devices_by_mode", {})[
            "output" if selected[2] else "input"
        ] = choice
        self.persist()

    def build_ui(self):
        """Compact dark dashboard using only the bundled Tkinter/ttk runtime."""
        screen_h = max(650, int(self.root.winfo_screenheight()))
        screen_w = max(980, int(self.root.winfo_screenwidth()))
        initial_h = max(650, min(1050, screen_h - 105))
        initial_w = max(980, min(1260, screen_w - 55))
        self.root.geometry(f"{initial_w}x{initial_h}")
        self.root.minsize(920, min(700, initial_h))
        colors = {
            "bg": "#0c1220",
            "card": "#161f31",
            "field": "#212e44",
            "text": "#f1f5fb",
            "muted": "#a0aec3",
            "border": "#2d3a50",
            "blue": "#468bff",
            "blue_hover": "#3475eb",
            "green": "#36d2a0",
            "red": "#f1848a",
        }
        self.root.configure(bg=colors["bg"])
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("LT.TFrame", background=colors["bg"])
        style.configure("LTCard.TFrame", background=colors["card"])
        style.configure("LT.TLabel", background=colors["bg"],
                        foreground=colors["text"], font=("Malgun Gothic", 10))
        style.configure("LTMuted.TLabel", background=colors["bg"],
                        foreground=colors["muted"], font=("Malgun Gothic", 9))
        style.configure("LTCard.TLabel", background=colors["card"],
                        foreground=colors["text"], font=("Malgun Gothic", 10))
        style.configure("LTCardMuted.TLabel", background=colors["card"],
                        foreground=colors["muted"], font=("Malgun Gothic", 9))
        style.configure("LTRadio.TRadiobutton", background=colors["card"],
                        foreground=colors["text"], font=("Malgun Gothic", 10))
        style.configure("LTCheck.TCheckbutton", background=colors["bg"],
                        foreground=colors["text"], font=("Malgun Gothic", 10))
        style.map("LTRadio.TRadiobutton", background=[("active", colors["card"])],
                  foreground=[("active", colors["text"])])
        style.map("LTCheck.TCheckbutton", background=[("active", colors["bg"])],
                  foreground=[("active", colors["text"])])
        style.configure("LT.TCombobox", fieldbackground=colors["field"],
                        background=colors["field"], foreground=colors["text"],
                        arrowcolor=colors["text"], bordercolor=colors["border"],
                        lightcolor=colors["border"], darkcolor=colors["border"],
                        padding=5)
        style.map("LT.TCombobox",
                  fieldbackground=[("readonly", colors["field"])],
                  foreground=[("readonly", colors["text"])])
        style.configure("LT.TButton", font=("Malgun Gothic", 9),
                        padding=(11, 8), background=colors["field"],
                        foreground=colors["text"], borderwidth=0)
        style.map("LT.TButton", background=[("active", "#334562")])
        style.configure("LTPrimary.TButton", font=("Malgun Gothic", 10, "bold"),
                        padding=(18, 10), background=colors["blue"],
                        foreground="#ffffff", borderwidth=0)
        style.map("LTPrimary.TButton",
                  background=[("active", colors["blue_hover"]),
                              ("disabled", "#37475d")],
                  foreground=[("disabled", "#8e99ab")])
        style.configure("LTDanger.TButton", font=("Malgun Gothic", 9, "bold"),
                        padding=(13, 8), background="#593037",
                        foreground="#ffdde0", borderwidth=0)
        style.map("LTDanger.TButton", background=[("active", "#74383f")])
                        
        outer = ttk.Frame(self.root, style="LT.TFrame", padding=(20, 15, 20, 14))
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer, style="LT.TFrame")
        header.pack(fill="x", pady=(0, 11))
        title_col = ttk.Frame(header, style="LT.TFrame")
        title_col.pack(side="left", fill="x", expand=True)
        ttk.Label(title_col, text="LiveTranslator", style="LT.TLabel",
                  font=("Segoe UI", 22, "bold")).pack(anchor="w")
        ttk.Label(title_col, text=f"v{updater.current_version()}  ·  PC 음성을 실시간 한국어 자막으로",
                  style="LTMuted.TLabel").pack(anchor="w", pady=(2, 0))
        self.live_label = tk.Label(header, text="● 대기 중", font=("Malgun Gothic", 10, "bold"),
                                   bg=colors["card"], fg=colors["green"],
                                   padx=14, pady=8, bd=0)
        self.live_label.pack(side="right", pady=(8, 0))

        shade = self.settings_layer = tk.Frame(self.root, bg=colors["bg"])
        close_settings = lambda event=None: self._set_setup_collapsed(True)
        shade.bind("<Button-1>", close_settings)
        self.root.bind("<Escape>", lambda e: close_settings() if not self.setup_collapsed else None, add="+")
        panel = tk.Frame(shade, bg=colors["card"], highlightthickness=1,
                         highlightbackground=colors["border"])
        panel.pack(fill="both", expand=True, padx=4, pady=4)
        bar = tk.Frame(panel, bg=colors["card"])
        bar.pack(fill="x", padx=16, pady=12)
        tk.Label(bar, text="설정", bg=colors["card"], fg=colors["text"],
                 font=("Malgun Gothic", 15, "bold")).pack(side="left")
        ttk.Button(bar, text="닫기  Esc", command=close_settings, style="LT.TButton").pack(side="right")
        viewport = tk.Canvas(panel, bg=colors["card"], highlightthickness=0)
        xbar = ttk.Scrollbar(panel, orient="horizontal", command=viewport.xview)
        ybar = ttk.Scrollbar(panel, orient="vertical", command=viewport.yview)
        viewport.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        viewport.pack(fill="both", expand=True, padx=12, pady=(0,12))
        win = tk.Frame(viewport, bg=colors["card"])
        region = viewport.create_window(0, 0, window=win, anchor="nw")
        def fit_settings(event):
            width, height = win.winfo_reqwidth(), win.winfo_reqheight()
            for scroll, needed, side, fill in (
                    (xbar, width > event.width, "bottom", "x"),
                    (ybar, height > event.height, "right", "y")):
                if needed and not scroll.winfo_manager():
                    scroll.pack(before=viewport, side=side, fill=fill)
                elif not needed and scroll.winfo_manager():
                    scroll.pack_forget()
            viewport.itemconfigure(region, width=max(width,event.width), height=max(height,event.height))
            viewport.configure(scrollregion=viewport.bbox("all"))
        viewport.bind("<Configure>", fit_settings)
        def size_panel(event=None):
            if event is not None and event.widget is not self.root:
                return
            if getattr(self, "setup_collapsed", True):
                return
            shade.place(relx=.5, rely=.5, anchor="center",
                        width=min(self.root.winfo_width()-24, win.winfo_reqwidth()+44),
                        height=min(self.root.winfo_height()-24, win.winfo_reqheight()+bar.winfo_reqheight()+56))
        self._position_settings = size_panel
        self.root.bind("<Configure>", size_panel, add="+")
        style.configure("Settings.TNotebook", background=colors["card"], borderwidth=0)
        style.configure("Settings.TNotebook.Tab", background=colors["field"],
                        foreground=colors["muted"], padding=(10,8))
        style.map("Settings.TNotebook.Tab", background=[("selected", colors["blue_hover"])],
                  foreground=[("selected", colors["text"])])
        tabs = ttk.Notebook(win)
        tabs.configure(style="Settings.TNotebook")
        self.settings_tabs = tabs
        tabs.pack(fill="both", expand=True)
        audio_page, engine_page, tools_page = [ttk.Frame(tabs, style="LTCard.TFrame", padding=12) for _ in range(3)]
        for page, title in zip((audio_page, engine_page, tools_page), ("입력 및 언어", "번역 엔진", "설치 및 고급 설정")):
            tabs.add(page, text="   "+title+"   ")
        # Large, clickable cards are easier to distinguish than plain radios.
        mode_card = tk.Frame(audio_page, bg=colors["card"], padx=14, pady=8)
        mode_card.pack(fill="x", pady=(0, 9))
        mode_card.grid_columnconfigure(1, weight=1, uniform="mode")
        mode_card.grid_columnconfigure(2, weight=1, uniform="mode")
        intro = tk.Frame(mode_card, bg=colors["card"], width=165)
        intro.grid(row=0, column=0, sticky="nw", padx=(2, 12), pady=(8, 0))
        tk.Label(intro, text="◉  사용 모드", bg=colors["card"], fg=colors["text"],
                 font=("Malgun Gothic", 12, "bold")).pack(anchor="w")
        tk.Label(intro, text="어떤 소리를 번역할까요?", bg=colors["card"],
                 fg=colors["muted"], font=("Malgun Gothic", 9)).pack(anchor="w", pady=(5, 0))
        self.mode_tiles = {}
        for column, key, icon, heading, detail in (
            (1, "output", "▣", "온라인 회의 · PC 출력 번역",
             "Teams, Zoom, 영상의 재생 소리"),
            (2, "input", "♩", "오프라인 회의 · 마이크 번역",
             "발표자, 회의실 등 주변 음성"),
        ):
            shell = tk.Frame(mode_card, bg=colors["border"], padx=2, pady=2, cursor="hand2")
            shell.grid(row=0, column=column, sticky="nsew",
                       padx=(0, 9) if column == 1 else (0, 0))
            inner = tk.Frame(shell, bg=colors["field"], padx=12, pady=7)
            inner.pack(fill="both", expand=True)
            line = tk.Frame(inner, bg=colors["field"])
            line.pack(fill="x")
            symbol = tk.Label(line, text=icon, bg=colors["field"], fg=colors["text"],
                              font=("Segoe UI Symbol", 16))
            symbol.pack(side="left", padx=(0, 8))
            name = tk.Label(line, text=heading, bg=colors["field"], fg=colors["text"],
                            font=("Malgun Gothic", 10, "bold"), anchor="w")
            name.pack(side="left", fill="x", expand=True)
            mark = tk.Label(line, text="○", bg=colors["field"], fg=colors["muted"],
                            font=("Segoe UI Symbol", 13))
            mark.pack(side="right")
            desc = tk.Label(inner, text=detail, bg=colors["field"],
                            fg=colors["muted"], font=("Malgun Gothic", 9),
                            anchor="w")
            desc.pack(fill="x", pady=(6, 0))
            self.mode_tiles[key] = (shell, inner, line, symbol, name, mark, desc)
            for widget in (shell, inner, line, symbol, name, mark, desc):
                widget.bind("<Button-1>", lambda event, selected=key:
                            self.select_audio_mode(selected))
        self.mode_description = tk.StringVar()
        self._update_mode_ui()

        source = tk.Frame(audio_page, bg=colors["card"], padx=15, pady=8)
        source.pack(fill="x", pady=(0, 9))
        heading_row = tk.Frame(source, bg=colors["card"])
        heading_row.pack(fill="x", pady=(0, 8))
        tk.Label(heading_row, text="◖  입력 소스", bg=colors["card"],
                 fg=colors["text"], font=("Malgun Gothic", 11, "bold")
                 ).pack(side="left", padx=(0, 12))
        tk.Label(heading_row, text="번역할 오디오 장치를 선택하세요",
                 bg=colors["card"], fg=colors["muted"],
                 font=("Malgun Gothic", 9)).pack(side="left")
        self.source_kind_label = tk.Label(
            heading_row, text="", bg=colors["card"], fg=colors["blue"],
            font=("Malgun Gothic", 9, "bold"))
        self.source_kind_label.pack(side="right")
        row = tk.Frame(source, bg=colors["card"])
        row.pack(fill="x", pady=(0, 7))
        self.source_tabs = {}
        for key, label in (("output", "◖  PC 출력"), ("input", "♩  마이크 입력")):
            tab = tk.Label(row, text=label, cursor="hand2",
                           padx=15, pady=8, font=("Malgun Gothic", 9, "bold"),
                           bd=1, relief="solid")
            tab.pack(side="left", padx=(0, 5))
            tab.bind("<Button-1>", lambda event, selected=key:
                     self.select_audio_mode(selected))
            self.source_tabs[key] = tab
        self.device_combo = ttk.Combobox(
            row, textvariable=self.device, state="readonly", style="LT.TCombobox")
        self.device_combo.pack(side="left", fill="x", expand=True, padx=(10, 7))
        self.device_combo.bind("<<ComboboxSelected>>", self.remember_selected_device)
        ttk.Button(row, text="↻ 새로고침", command=self.refresh,
                   style="LT.TButton").pack(side="left", padx=(0, 6))
        ttk.Button(row, text="소리 찾기", command=self.scan_audio,
                   style="LT.TButton").pack(side="left")
        ttk.Separator(source, orient="horizontal").pack(fill="x", pady=(0, 10))
        row = tk.Frame(source, bg=colors["card"])
        row.pack(fill="x")
        tk.Label(row, text="⚙  번역 설정", font=("Malgun Gothic", 10, "bold"),
                 bg=colors["card"], fg=colors["text"]).pack(side="left", padx=(0, 25))
        ttk.Label(row, text="원본 언어", style="LTCardMuted.TLabel").pack(side="left", padx=(0, 7))
        ttk.Combobox(row, values=["en", "ja", "ko", "auto"], state="readonly",
                     textvariable=self.language, width=8,
                     style="LT.TCombobox").pack(side="left", padx=(0, 22))
        ttk.Label(row, text="음성 인식 · 자동 최적화", style="LTCardMuted.TLabel").pack(side="left", padx=(0, 8))
        self.profile_combo = ttk.Combobox(
            row, values=["품질 우선", "실시간 우선"], state="readonly",
            textvariable=self.asr_profile, width=12, style="LT.TCombobox")
        self.profile_combo.pack(side="left")
        ttk.Checkbutton(row, text="한국어 원문 유지", variable=self.keep_korean,
                        command=self.persist).pack(side="left", padx=10)
        ttk.Label(source, text="한국어 원문 유지 · 영어/일본어 대화 중 한국어는 번역 없이 표시합니다. 다음 녹음부터 적용됩니다.",
                  style="LTCardMuted.TLabel").pack(anchor="w", pady=(6, 0))

        self._update_mode_ui()

        engine_card = ttk.Frame(engine_page, style="LTCard.TFrame", padding=(15, 8))
        engine_card.pack(fill="x", pady=(0, 9))
        row = ttk.Frame(engine_card, style="LTCard.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="번역 엔진", style="LTCard.TLabel",
                  font=("Malgun Gothic", 11, "bold")).pack(side="left", padx=(0, 20))
        ttk.Radiobutton(row, text="Hy-MT · 오프라인", variable=self.engine,
                        value="hymt", style="LTRadio.TRadiobutton").pack(side="left", padx=(0, 16))
        ttk.Radiobutton(row, text="Google Cloud · 온라인", variable=self.engine,
                        value="google", style="LTRadio.TRadiobutton").pack(side="left", padx=(0, 16))
        ttk.Radiobutton(row, text="Argos · 경량 오프라인", variable=self.engine,
                        value="argos", style="LTRadio.TRadiobutton").pack(side="left")
        self.hym_model_combo = ttk.Combobox(row, values=["Hy-MT2", "Hy-MT3"],
            textvariable=self.hym_model, state="readonly", width=10, style="LT.TCombobox")
        self.hym_model_combo.pack(side="left", padx=(12, 0))
        tools = ttk.Frame(tools_page, style="LTCard.TFrame")
        tools.pack(fill="x")
        self.engine_tools_frame = tools
        asr_row = ttk.Frame(tools, style="LTCard.TFrame")
        asr_row.pack(fill="x", pady=(7, 6))
        ttk.Label(asr_row, text="음성 인식 (고급)", style="LTCardMuted.TLabel").pack(side="left", padx=(0, 12))
        ttk.Combobox(
            asr_row, values=["auto", "base", "small", "tiny", "medium"], state="readonly",
            textvariable=self.model, width=10, style="LT.TCombobox"
        ).pack(side="left", padx=(0, 12))
        ttk.Label(asr_row, text="자막 간격", style="LTCardMuted.TLabel"
                  ).pack(side="left", padx=(0, 8))
        ttk.Combobox(
            asr_row, values=["2", "3", "4", "5", "6", "8"],
            state="readonly", textvariable=self.seconds, width=5,
            style="LT.TCombobox"
        ).pack(side="left", padx=(0, 7))
        ttk.Label(
            asr_row, text="초 · 품질 우선은 최소 5초 문맥을 사용합니다. 모델을 직접 선택하면 해당 모델을 유지합니다.",
            style="LTCardMuted.TLabel"
        ).pack(side="left")

        def tool_row(title):
            line = ttk.Frame(tools, style="LTCard.TFrame")
            line.pack(fill="x", pady=8)
            ttk.Label(line, text=title, width=16, style="LTCardMuted.TLabel").pack(side="left")
            return line
        local = tool_row("Hy-MT")
        ttk.Combobox(local, values=["Hy-MT2","Hy-MT3"], textvariable=self.hym_model,
                     state="readonly", width=10, style="LT.TCombobox").pack(side="left", padx=(0,8))
        packs = tool_row("Argos")
        cloud = tool_row("Google Cloud")
        checks = tool_row("진단")
        self.hym_install_btn = ttk.Button(
            local, text="선택 모델 설치", command=self.install_hymt, style="LT.TButton"
        )
        self.hym_install_btn.pack(side="left", padx=(0, 6))
        ttk.Button(local, text="설치 오류 확인", command=self.show_hymt_install_error,
                   style="LT.TButton").pack(side="left", padx=(0, 6))
        ttk.Button(local, text="llama.cpp 실행기 선택",
                   command=self.choose_hymt_server, style="LT.TButton").pack(side="left")
        ttk.Button(cloud, text="Google API 키 설정",
                   command=self.configure_google_key, style="LT.TButton").pack(side="left")
        ttk.Button(checks, text="번역 비교", command=self.compare_translation_profiles,
                   style="LT.TButton").pack(side="left", padx=(6, 0))
        ttk.Button(checks, text="음성 품질 검사", command=self.run_audio_quality_check,
                   style="LT.TButton").pack(side="left", padx=(6, 0))
        meeting_row = ttk.Frame(engine_card, style="LTCard.TFrame")
        meeting_row.pack(fill="x")
        self.meeting_mode = tk.StringVar(value=self.settings.get("meeting_mode", "비즈니스"))
        ttk.Label(meeting_row, text="Hy-MT 영어 번역 모드", style="LTCardMuted.TLabel").pack(side="left")
        modes = ttk.Combobox(meeting_row, state="readonly", width=12, textvariable=self.meeting_mode,
                            values=("비즈니스", "기술 회의", "일반 대화"))
        modes.pack(side="left", padx=8)
        modes.bind("<<ComboboxSelected>>", self.set_meeting_mode)
        ttk.Button(meeting_row, text="사용자 용어 사전", command=self.edit_terms,
                   style="LT.TButton").pack(side="left", pady=4)
        ttk.Checkbutton(meeting_row,text="종료 후 재번역",variable=self.refine,command=self.persist).pack(side="left",padx=6)
        self.engine_hint_label = ttk.Label(
            tools_page, wraplength=650,
            text="Hy-MT2 / Hy-MT3 최초 설치에는 모델 및 CPU 실행기 다운로드가 필요합니다. "
                 "Google Cloud는 API 요금 및 외부 텍스트 전송이 발생할 수 있습니다.",
            style="LTCardMuted.TLabel")

        self.engine_hint_label.pack(anchor="w", pady=10)
        self.setup_collapsed = True
        actions = ttk.Frame(outer, style="LT.TFrame")
        actions.pack(fill="x", pady=(1, 9))
        self.setup_toggle_btn = ttk.Button(
            actions, text="설정", command=self.toggle_setup_panels,
            style="LT.TButton")
        self.setup_toggle_btn.pack(side="right", padx=(8, 0))
        self.start_btn = ttk.Button(actions, text="▶  번역 시작", command=self.start,
                                    style="LTPrimary.TButton")
        self.start_btn.pack(side="left", padx=(0, 7))
        self.stop_btn = ttk.Button(actions, text="■  중지", command=self.stop,
                                   state="disabled", style="LT.TButton")
        self.stop_btn.pack(side="left", padx=(0, 7))
        ttk.Button(actions, text="자막 지우기", command=self.clear_output,
                   style="LT.TButton").pack(side="left")
        ttk.Checkbutton(actions, text="항상 위에 자막", variable=self.overlay_enabled,
                        command=self.toggle_overlay,
                        style="LTCheck.TCheckbutton").pack(side="right")
        ttk.Checkbutton(actions, text="원문·번역 + AI 요약 TXT 2개 저장", variable=self.save_enabled,
                        style="LTCheck.TCheckbutton").pack(side="right", padx=(0, 16))

        status_panel = ttk.Frame(outer, style="LTCard.TFrame", padding=(15, 7))
        status_panel.pack(fill="x", pady=(0, 9))
        status_heading = ttk.Frame(status_panel, style="LTCard.TFrame")
        status_heading.pack(fill="x", pady=(0, 7))
        tk.Label(status_heading, text="●  LIVE", bg=colors["card"],
                 fg=colors["green"], font=("Malgun Gothic", 10, "bold")
                 ).pack(side="left", padx=(0, 17))
        ttk.Label(status_heading, textvariable=self.status, style="LTCard.TLabel",
                  wraplength=940).pack(side="left", fill="x", expand=True)
        meter = ttk.Frame(status_panel, style="LTCard.TFrame")
        meter.pack(fill="x")
        ttk.Label(meter, text="입력 레벨", style="LTCardMuted.TLabel").pack(side="left", padx=(0, 12))
        ttk.Progressbar(meter, variable=self.audio_meter, maximum=100,
                        length=150).pack(side="left", padx=(0, 12))
        self.audio_meter_label = ttk.Label(meter, textvariable=self.audio_state,
                                            style="LTCardMuted.TLabel")
        self.audio_meter_label.pack(side="left", fill="x", expand=True)

        footer = ttk.Frame(outer, style="LT.TFrame")
        footer.pack(side="bottom", fill="x")
        ttk.Button(packs, text="EN 모델 설치",
                   command=lambda: self.install_pack("en"),
                   style="LT.TButton").pack(side="left", padx=(0, 5))
        ttk.Button(packs, text="JA 모델 설치",
                   command=lambda: self.install_pack("ja"),
                   style="LT.TButton").pack(side="left", padx=(0, 5))
        ttk.Button(checks, text="모델 진단", command=self.diagnose_models,
                   style="LT.TButton").pack(side="left")
        ttk.Button(footer, text="프로그램 종료", command=self.close,
                   style="LTDanger.TButton").pack(side="right")
        ttk.Button(footer, text="업데이트 확인", command=self.check_update,
                   style="LT.TButton").pack(side="right", padx=(0, 7))
        ttk.Button(footer,text="최종 번역",command=self.show_final,style="LT.TButton").pack(side="right",padx=4)
        ttk.Button(footer, text="기록 폴더 열기",
                   command=self.open_transcripts_folder,
                   style="LT.TButton").pack(side="right", padx=(0, 7))

        views = ttk.Notebook(outer)
        views.pack(fill="both", expand=True, pady=(0, 7))
        page = ttk.Frame(views, style="LTCard.TFrame")
        views.add(page, text="  화자별 대화  ")
        self.conversation = Conversation(page, colors, self)
        self.root.bind("<Control-o>",self.conversation.toggle_original,add="+")
        transcript = ttk.Panedwindow(views, orient="vertical")
        views.add(transcript, text="  원문 / 번역 분할  ")
        self.transcript_splitter = transcript


        def transcript_pane(label_text):
            pane = ttk.Frame(transcript, style="LTCard.TFrame", padding=(13, 10))
            ttk.Label(pane, text=label_text, style="LTCard.TLabel",
                      font=("Malgun Gothic", 11, "bold")).pack(anchor="w", pady=(0, 6))
            text_row = ttk.Frame(pane, style="LTCard.TFrame")
            text_row.pack(fill="both", expand=True)
            text_box = tk.Text(
                text_row, height=9, wrap="word", undo=False,
                font=("Malgun Gothic", 11), bg=colors["field"], fg=colors["text"],
                insertbackground=colors["text"], selectbackground="#315c9c",
                selectforeground="#ffffff", padx=11, pady=10,
                relief="flat", bd=0, highlightthickness=0,
            )
            text_box.pack(side="left", fill="both", expand=True)
            scroll = ttk.Scrollbar(text_row, orient="vertical", command=text_box.yview)
            scroll.pack(side="right", fill="y")
            text_box.configure(yscrollcommand=scroll.set)
            return pane, text_box

        orig_pane, self.original = transcript_pane("원문  /  Speech to text")
        ko_pane, self.translated = transcript_pane("한국어 번역  /  Translation")
        self.translated.tag_configure("draft_translation", foreground=colors["muted"])
        self._last_confirmed_overlay = ""
        transcript.add(orig_pane, weight=1)
        transcript.add(ko_pane, weight=1)
        self._last_transcript_height = 0
        transcript.bind("<Configure>", self._on_transcript_resize)
        self.root.after_idle(self._balance_transcript_panes)

        self.overlay = tk.Toplevel(self.root)
        self.overlay.title("LiveTranslator 자막")
        self.overlay.geometry("950x150+150+650")
        self.overlay.configure(bg="#121820")
        self.overlay.attributes("-topmost", True)
        self.overlay_text = tk.Label(
            self.overlay, text="한국어 자막",
            font=("Malgun Gothic", 22, "bold"),
            bg="#121820", fg="white", wraplength=900,
        )
        self.overlay_text.pack(fill="both", expand=True)
        self.overlay.protocol("WM_DELETE_WINDOW", self.hide_overlay)
        self.overlay.withdraw()

    def set_live_indicator(self, state):
        if not hasattr(self, "live_label"):
            return
        if state == "running":
            self.live_label.configure(text="● 번역 중", fg="#36d2a0")
        elif state == "stopping":
            self.live_label.configure(text="● 중지 중", fg="#f9bd79")
        else:
            self.live_label.configure(text="● 대기 중", fg="#36d2a0")

    def _balance_transcript_panes(self):
        """Initialize a visibly balanced transcript layout after Tk geometry settles."""
        splitter = getattr(self, "transcript_splitter", None)
        if splitter is None:
            return
        try:
            if len(splitter.panes()) == 2:
                height = splitter.winfo_height()
                if height > 2:
                    splitter.sashpos(0, height // 2)
                    self._last_transcript_height = height
        except tk.TclError:
            pass

    def _on_transcript_resize(self, event=None):
        """Keep the original and Korean panes equally usable as height changes."""
        splitter = getattr(self, "transcript_splitter", None)
        if splitter is None:
            return
        height = splitter.winfo_height()
        if height <= 2 or height == self._last_transcript_height:
            return
        self._last_transcript_height = height
        try:
            splitter.sashpos(0, height // 2)
        except tk.TclError:
            pass

    def _set_setup_collapsed(self, collapsed):
        if not hasattr(self, "settings_layer") or self.setup_collapsed == collapsed:
            return
        self.setup_collapsed = collapsed
        if collapsed:
            self.settings_layer.place_forget()
            self.setup_toggle_btn.focus_set()
        else:
            self._position_settings()
            self.settings_layer.lift()
            self.settings_tabs.focus_set()

    def toggle_setup_panels(self):
        self._set_setup_collapsed(not self.setup_collapsed)

    def open_transcripts_folder(self):
        """Open the saved records folder, not just its path."""
        try:
            TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                os.startfile(str(TRANSCRIPTS))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(TRANSCRIPTS)])
            else:
                subprocess.Popen(["xdg-open", str(TRANSCRIPTS)])
        except (OSError, ValueError) as exc:
            messagebox.showerror("기록 폴더 열기 실패", str(exc))

    def _create_transcript_session(self):
        """One dated TXT file per translation session, never a daily append log."""
        TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
        started = self.session_started_at or datetime.datetime.now()
        engine = {"argos": "Argos", "hymt": "Hy-MT2", "google": "Google"}.get(
            self.session_engine, "Unknown"
        )
        if self.session_engine == "hymt":
            engine = getattr(self, "session_hym_version", "Hy-MT2")
        lang = self.session_language if self.session_language in ("en", "ja", "ko", "auto") else "auto"
        base_name = f"{started:%Y-%m-%d_%H-%M-%S}_{engine}_{lang}"
        header = (
            f"LiveTranslator · {started:%Y-%m-%d %H:%M:%S}\n"
            f"번역 엔진: {engine} | 원본 언어: {lang}\n"
            + "=" * 48 + "\n\n"
        )
        for index in range(1000):
            suffix = f"_{index:02d}" if index else ""
            path = TRANSCRIPTS / (base_name + suffix + ".txt")
            summary_path = TRANSCRIPTS / (base_name + suffix + "_AI요약.txt")
            if summary_path.exists():
                continue
            try:
                # x is atomic: never overwrite records from a prior session.
                with path.open("x", encoding="utf-8-sig") as handle:
                    handle.write(header)
                self.session_record_path = path
                self.session_summary_path = summary_path
                try:
                    with summary_path.open("x", encoding="utf-8-sig") as summary:
                        summary.write(
                            f"LiveTranslator AI 회의 요약 · {started:%Y-%m-%d %H:%M:%S}\n"
                            "상태: 번역 종료 후 로컬 AI 요약 생성 대기\n"
                        )
                except OSError:
                    path.unlink(missing_ok=True)
                    self.session_record_path = None
                    self.session_summary_path = None
                    raise
                return
            except FileExistsError:
                continue
        raise OSError("번역 세션 기록 파일을 생성할 수 없습니다.")

    def install_voice(self):
        if getattr(self, "_voice_busy", False):
            return
        from streaming_pipeline import SpeakerEncoder
        self._voice_busy = True
        self.conversation.engine.set("설치 준비 중…")
        def job():
            try:
                model = SpeakerEncoder(APP_DIR/"voices", lambda x:self.events.put(("voice_info",x)))
                probe = np.sin(np.arange(16000,dtype="float32")*.09)*.1
                if model(probe) is None:
                    raise RuntimeError("화자 모델 출력 검증 실패")
                self.events.put(("voice_done", (True,"WeSpeaker 준비 완료 · 다음 녹음부터 적용")))
            except Exception as exc:
                self.events.put(("voice_done", (False,"기본 추정 사용 · "+str(exc)[:100])))
        threading.Thread(target=job,daemon=True).start()

    def retry_line(self, source, index, win, field, msg):
        if re.search("[가-힣]", source):
            field.delete("1.0","end")
            field.insert("1.0",source)
            msg.set("한국어 원문 유지 · 저장을 눌러 적용하세요.")
            return
        if not source:
            return
        if self.running or self.summary_running or self._translation_compare_busy or self._hym_install_busy:
            messagebox.showinfo("재번역", "녹음·요약·모델 작업이 끝난 후 다시 시도하세요.",parent=win)
            return
        from streaming_pipeline import HyMT2Backend, hym_ready
        version = self._selected_hym_version()
        folder, server = hym_config(self.settings, version)
        if not hym_ready(folder,server,model_version=version):
            messagebox.showinfo("재번역", "선택한 Hy-MT 모델을 먼저 설치하세요.",parent=win)
            return
        lang = getattr(self, "session_language", "en")
        lang = "ja" if lang=="ja" or re.search("[ぁ-ヿ]",source) else "en"
        key = self.conversation.rows[index][0]
        context = "\n".join(r[3] for r in self.conversation.rows[:index] if r[0]==key)[-480:]
        self._translation_compare_busy = True
        msg.set("로컬 재번역 중…")
        def job():
            backend = None
            try:
                backend = HyMT2Backend(folder,server_path=server,model_version=version)
                backend.user_terms = dict(self.settings.get("user_terms",{}))
                backend.mode = self.settings.get("meeting_mode","비즈니스")
                backend.start(threading.Event(),lambda _:None)
                result = backend.translate_final(source,lang,can_review=lambda:True,previous_source=context)
                self.events.put(("line_done",(win,field,msg,result,None)))
            except Exception as exc:
                self.events.put(("line_done",(win,field,msg,None,str(exc)[:125])))
            finally:
                if backend:
                    backend.stop()
        threading.Thread(target=job,daemon=True).start()

    def sync_dialogue(self):
        """Replace only entries we wrote. Refuse to overwrite external edits."""
        chat = self.conversation
        if chat.rows:
            key,start,_,_,target,warning = chat.rows[-1]
            self._last_confirmed_overlay = chat.label(key)+"  "+chat.stamp(start)+"  "+("⚠ " if warning else "")+target
            self.overlay_text.config(text=self._last_confirmed_overlay)
        entries = getattr(self,"_saved_rows",{})
        if not entries or not self.session_record_path:
            return
        path = self.session_record_path
        try:
            original = path.read_bytes()
            edits = []
            for idx,(offset,old,line) in sorted(entries.items()):
                if idx>=len(chat.rows):
                    continue
                if original[offset:offset+len(old)] != old:
                    raise OSError("외부에서 변경된 기록은 덮어쓰지 않습니다.")
                key,start,_,source,target,warning = chat.rows[idx]
                stamp = old.splitlines()[0].decode("utf-8")
                label = chat.label(key)+"  "+chat.stamp(start)
                translation = (warning+" · " if warning else "")+target
                new = self.record_block(stamp,f"[{label}] {source}",translation)
                edits.append((idx,offset,old,new,line,translation))
            if not any(old!=new for _,_,old,new,_,_ in edits):
                return
            chunks, pos, shift = [],0,0
            updated = {}
            for idx,offset,old,new,line,translation in edits:
                chunks.extend([original[pos:offset],new])
                updated[idx] = (offset+shift,new,line)
                shift += len(new)-len(old)
                pos = offset+len(old)
            chunks.append(original[pos:])
            import tempfile
            with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
                temp = Path(out.name)
                out.write(b"".join(chunks))
            try:
                if path.read_bytes()!=original:
                    raise OSError("기록 파일이 변경되었습니다.")
                os.replace(temp,path)
            finally:
                temp.unlink(missing_ok=True)
            entries.update(updated)
            for _,_,_,_,line,translation in edits:
                self.session_ko_lines[line] = "" if translation.startswith("⚠") else translation
            self.status.set("화자별 대화 및 TXT 반영 완료 · 기존 요약은 유지됩니다.")
        except OSError as exc:
            self.status.set(f"기록 수정 실패 · {exc}")

    @staticmethod
    def record_block(stamp,original,translated):
        if (re.search("[가-힣]",translated) and
                (original == translated or original.endswith("] " + translated))):
            return (f"{stamp}\n[한국어 원문]\n{original.strip()}\n"+"-"*48+"\n\n").encode("utf-8")
        return (f"{stamp}\n[원문]\n{original.strip()}\n[한국어 번역]\n{translated.strip()}\n"
                + "-"*48+"\n\n").encode("utf-8")

    def save_transcript(self, original, translated):
        """Keep each translated English/Japanese sentence next to its Korean."""
        if not self.save_enabled.get():
            return
        if not isinstance(original, str) or not isinstance(translated, str):
            return
        if not original.strip() and not translated.strip():
            return
        try:
            if self.session_record_path is None:
                self._create_transcript_session()
            block = self.record_block(f"[{datetime.datetime.now():%H:%M:%S}]",original,translated)
            with self.session_record_path.open("ab") as handle:
                offset = handle.tell()
                handle.write(block)
            if hasattr(self,"conversation") and self.conversation.rows:
                self._saved_rows[len(self.conversation.rows)-1] = (offset,block,len(self.session_ko_lines))
            self.session_ko_lines.append("" if translated.startswith("⚠") else translated.strip())
        except OSError as exc:
            self.save_enabled.set(False)
            self.status.set(f"TXT 기록 저장 실패 · 저장 옵션 해제됨: {exc}")

    @staticmethod
    def _summary_chunks(lines, max_chars=1100):
        """Chunk all spoken Korean in order without silently losing long calls."""
        chunks = []
        current = ""
        for line in lines:
            line = " ".join(str(line).split())
            if not line:
                continue
            while line:
                space = max_chars - len(current) - (1 if current else 0)
                if space <= 0:
                    chunks.append(current)
                    current = ""
                    continue
                if len(line) <= space:
                    current += (" " if current else "") + line
                    break
                cut = line.rfind(" ", 0, space + 1)
                if cut <= 0:
                    cut = space
                current += (" " if current else "") + line[:cut]
                chunks.append(current)
                current = ""
                line = line[cut:].lstrip()
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _summary_evidence(passage, max_chars=650):
        """Copy salient spoken sentences verbatim, never generate inferred facts."""
        # Short bounded passages can have several unrelated topics. The
        # selected evidence emphasizes specific amounts, decisions and actions.
        sentences = [
            item.strip() for item in
            re.split(r"(?<=[.!?。])\s+|(?<=니다\.)\s+", passage)
            if item.strip()
        ]
        cues = re.compile(
            r"\d|연장|결제|기한|주문|배송|고객|지불|계약|"
            r"예외|허용|승인|확정|검토|가능|보내|메일|"
            r"납기|담당|조치|요청|예정|미정|"
            r"extend|payment|order|invoice|cash.flow",
            re.IGNORECASE,
        )
        ranked = sorted(
            enumerate(sentences),
            key=lambda pair: (not bool(cues.search(pair[1])), pair[0]),
        )
        chosen = []
        remaining = max_chars
        for _, sentence in ranked:
            if not cues.search(sentence):
                continue
            if len(sentence) + 2 > remaining:
                continue
            chosen.append(sentence)
            remaining -= len(sentence) + 2
        return "\n".join(chosen)

    def _create_ai_summary(self, summary_path, korean_lines, server_path):
        """Run after the last caption has been persisted, without blocking Tk."""
        from streaming_pipeline import HyMT2Backend, hym_ready
        version = getattr(self, "session_hym_version", "Hy-MT2")
        folder = HYM3_DIR if version == "Hy-MT3" else HYM_DIR
        if not hym_ready(folder, server_path, model_version=version):
            raise RuntimeError(
                f"로컬 {version}이 설치되지 않아 AI 요약을 생성할 수 없습니다. "
                "설치 / 고급 설정에서 모델을 설치한 뒤 새 회의를 기록하세요."
            )
        backend = HyMT2Backend(folder, server_path=server_path, model_version=version)
        try:
            backend.start(
                threading.Event(),
                lambda msg: self.events.put(("summary_status", msg)),
            )
            parts = self._summary_chunks(korean_lines)
            if not parts:
                raise RuntimeError("번역된 음성이 없어 요약할 내용이 없습니다.")
            # Summarize every passage; do not truncate the full meeting.
            partials = []
            for i, part in enumerate(parts, 1):
                self.events.put(("summary_status", f"AI 요약 작성 중 ({i}/{len(parts)})"))
                partials.append(backend.summarize_korean(
                    part, evidence=self._summary_evidence(part)
                ))
            if len(partials) == 1:
                result = partials[0]
            else:
                # Preserve per-section findings even if the tiny model cannot
                # reliably consolidate an hours-long meeting into one answer.
                result = "\n\n".join(
                    f"[구간 {i}]\n{item}" for i, item in enumerate(partials, 1)
                )
            with summary_path.open("w", encoding="utf-8-sig") as handle:
                handle.write(
                    "LiveTranslator · AI 회의 요약\n"
                    f"요약 엔진: {version} (로컬 / 오프라인)\n"
                    "참고: 음성 인식·번역 오류가 요약에도 반영될 수 있습니다.\n"
                    "주의: 제안·검토·잠정 수락은 최종 계약 확정과 다릅니다.\n"
                    + "=" * 48 + "\n\n" + result + "\n"
                )
        finally:
            backend.stop()

    def show_final(self):
        if getattr(self,"final_window",None) is not None and self.final_window.winfo_exists():
            self.final_window.lift()
            return
        win = self.final_window = tk.Toplevel(self.root)
        win.title("화자별 최종 번역")
        win.geometry("760x560")
        self.final_state = tk.StringVar(value=self.final_status)
        ttk.Label(win,textvariable=self.final_state,wraplength=700,padding=10).pack(fill="x")
        row = ttk.Frame(win)
        row.pack(side="bottom",pady=6)
        ttk.Button(row,text="최종 번역 다시 실행",command=self.rerun_final).pack(side="left",padx=4)
        ttk.Button(row,text="재번역 중지",command=lambda:self.final_cancel.set()).pack(side="left",padx=4)
        self.final_view = tk.Text(win,wrap="word",font=("Malgun Gothic",12),padx=18,pady=14)
        bar = ttk.Scrollbar(win,orient="vertical",command=self.final_view.yview)
        bar.pack(side="right",fill="y")
        self.final_view.configure(yscrollcommand=bar.set)
        self.final_view.pack(fill="both",expand=True)
        self.final_view.insert("end","".join(self.final_lines))
        self.final_view.configure(state="disabled")

    def final_update(self, status, line=""):
        self.final_status = status
        if line:
            self.final_lines.append(line)
        if getattr(self,"final_window",None) is not None and self.final_window.winfo_exists():
            self.final_state.set(status)
            if line:
                self.final_view.configure(state="normal")
                self.final_view.insert("end",line)
                self.final_view.configure(state="disabled")
                self.final_view.see("end")

    def rerun_final(self):
        """Let the user refine and summarize a session that ended with a problem."""
        if (self.running or self.summary_running or self._translation_compare_busy
                or self._hym_install_busy):
            messagebox.showinfo("최종 번역","진행 중인 작업이 끝난 뒤 다시 시도하세요.",parent=self.final_window)
            return
        self.final_lines.clear()
        self.final_view.configure(state="normal")
        self.final_view.delete("1.0","end")
        self.final_view.configure(state="disabled")
        if not self.start_refinement(requested=True):
            messagebox.showinfo("최종 번역","Hy-MT로 번역한 대화가 있어야 실행할 수 있습니다.",parent=self.final_window)

    def start_refinement(self, requested=False):
        if not ((requested or getattr(self,"session_refine",False)) and self.session_engine=="hymt"
                and self.conversation.rows):
            return False
        chat = self.conversation
        rows, fixed = list(chat.rows), set(chat.fixed)
        labels = {r[0]: chat.label(r[0]) for r in rows}
        langs = dict(chat.languages)
        saved = set(self._saved_rows)
        # Never persist a grouped paragraph containing unsaved speech.
        for i in range(1,len(rows)):
            if (i in saved) != (i-1 in saved):
                fixed.update((i-1,i))
        settings = dict(self.settings)
        version = self.session_hym_version
        path = self.session_record_path
        self.summary_running = True
        self.final_cancel = threading.Event()
        cancel = self.final_cancel
        self.final_update("화자별 최종 번역 준비 중")
        def work():
            backend = None
            output = []
            warnings = 0
            def publish(n,total,group,target,warning):
                nonlocal warnings
                warnings += bool(warning)
                stamp = Conversation.stamp(group["start"])
                text = f'{stamp}  {labels[group["key"]]}\n'
                if warning:
                    text += "⚠ "+warning.removeprefix("⚠").strip()+"\n"
                text += target+"\n\n"
                if set(group["indices"]) <= saved:
                    output.append(text)
                self.events.put(("refined",(f"최종 번역 {n}/{total}",text)))
            try:
                from streaming_pipeline import HyMT2Backend, finalize_dialogue
                backend = HyMT2Backend(*hym_config(settings,version),model_version=version)
                backend.mode = settings.get("meeting_mode","비즈니스")
                backend.user_terms = dict(settings.get("user_terms",{}))
                backend.start(cancel,lambda _:None)
                finalize_dialogue(rows,fixed,langs,backend,cancel,publish)
                status = "최종 번역 중지 · 실시간 기록 유지" if cancel.is_set() else "최종 번역 완료"
                if warnings and not cancel.is_set():
                    status = f"최종 번역 검토 필요 · {warnings}개 구간 확인"
                if path and output and not cancel.is_set():
                    dest = path.with_name(path.stem+"_최종번역.txt")
                    for number in range(2,1000):
                        if not dest.exists():
                            break
                        dest = path.with_name(f"{path.stem}_최종번역_{number}.txt")
                    with dest.open("x",encoding="utf-8-sig") as handle:
                        handle.writelines(output)
                    status += " · "+dest.name
            except Exception as exc:
                status = "최종 번역 중지" if cancel.is_set() else "최종 번역 실패 · "+str(exc)[:120]
            finally:
                if backend:
                    try:
                        backend.stop()
                    except Exception:
                        pass
                self.events.put(("refine_done",status))
        threading.Thread(target=work,name="LiveTranslatorFinal",daemon=True).start()
        return True

    def _start_ai_summary(self):
        if self.summary_running or not self.session_summary_path:
            return
        summary_path = self.session_summary_path
        lines = list(self.session_ko_lines)
        _, server_path = hym_config(self.settings, getattr(self, "session_hym_version", "Hy-MT2"))
        self.summary_running = True
        def worker():
            try:
                self._create_ai_summary(summary_path, lines, server_path)
                self.events.put(("summary_complete", summary_path.name))
            except Exception as exc:
                # Keep the second file, but never claim a failed inference is AI output.
                try:
                    with summary_path.open("w", encoding="utf-8-sig") as file:
                        file.write(
                            "LiveTranslator · AI 회의 요약\n"
                            "상태: 생성 실패\n"
                            f"원인: {exc}\n"
                        )
                except OSError:
                    pass
                self.events.put(("summary_error", str(exc)))
        threading.Thread(target=worker, name="LiveTranslatorSummary", daemon=True).start()

    def _show_translation_preview(self, text):
        """Replace only the provisional caption, never the confirmed history."""
        if hasattr(self, "conversation"):
            self.conversation.stage("draft", text)
        ranges = self.translated.tag_ranges("draft_translation")
        for index in range(len(ranges) - 2, -1, -2):
            self.translated.delete(ranges[index], ranges[index + 1])
        if text:
            self.translated.insert("end", "[임시] " + text + "\n", ("draft_translation",))
            self.translated.see("end")
            self.overlay_text.config(text="[임시] " + text)
        else:
            self.overlay_text.config(text=getattr(self, "_last_confirmed_overlay", ""))

    def clear_output(self):
        """Clear displayed captions without stopping capture or deleting TXT logs."""
        if hasattr(self, "conversation"):
            self._saved_rows = {}
            self.conversation.reset()
            self.conversation.pending.configure(text="")
        self.original.delete("1.0", "end")
        self.translated.delete("1.0", "end")
        self.overlay_text.config(text="")
        self._last_confirmed_overlay = ""
        retained = []
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] not in ("original", "result", "preview", "stage"):
                    retained.append(event)
        except queue.Empty:
            pass
        for event in retained:
            self.events.put_nowait(event)
        self.status.set("화면 자막을 지웠습니다. 번역이 실행 중이면 다음 자막부터 다시 표시됩니다.")

    def hide_overlay(self):
        self.overlay_enabled.set(False)
        self.overlay.withdraw()

    def toggle_overlay(self):
        if self.overlay_enabled.get():
            self.overlay.deiconify()
        else:
            self.overlay.withdraw()

    def _update_mode_ui(self):
        offline = self.mode.get() == "input"
        if hasattr(self, "mode_description"):
            self.mode_description.set(
                "오프라인 회의: 마이크로 발표자의 소리를 번역합니다."
                if offline else "온라인 회의: PC에서 재생되는 소리를 번역합니다."
            )
        if hasattr(self, "source_kind_label"):
            self.source_kind_label.config(
                text="마이크 입력" if offline else "PC 출력 / Loopback")
        for key, widgets in getattr(self, "mode_tiles", {}).items():
            shell, inner, line, symbol, heading, mark, desc = widgets
            selected = key == self.mode.get()
            shell.config(bg="#368dff" if selected else "#3b4b66")
            background = "#1a3a70" if selected else "#212e44"
            for widget in (inner, line, symbol, heading, mark, desc):
                widget.config(bg=background)
            mark.config(text="●" if selected else "○",
                        fg="#80c1ff" if selected else "#a0aec3")
            heading.config(fg="#ffffff" if selected else "#e1eaf7")
        for key, widget in getattr(self, "source_tabs", {}).items():
            selected = key == self.mode.get()
            widget.config(bg="#2779ed" if selected else "#212e44",
                          fg="#ffffff" if selected else "#b9c9e0",
                          highlightbackground="#2779ed" if selected else "#3b4b66",
                          highlightthickness=1)

    def select_audio_mode(self, new_mode):
        if new_mode == self.mode.get():
            return
        if self.running or self._audio_scan_busy:
            messagebox.showinfo("입력 모드", "번역과 소리 찾기를 중지한 후 모드를 바꿔주세요.")
            return
        self.mode.set(new_mode)
        self.switch_audio_mode()

    def switch_audio_mode(self):
        """Change source type, never capture microphone and loopback together."""
        if self.running or self._audio_scan_busy:
            current = self.devices[self.device_combo.current()] if (
                self.devices and self.device_combo.current() >= 0
            ) else None
            if current is not None:
                self.mode.set("output" if current[2] else "input")
            self._update_mode_ui()
            messagebox.showinfo("입력 모드", "번역과 소리 찾기를 중지한 후 모드를 바꿔주세요.")
            return
        self._update_mode_ui()
        self._show_mode_devices()
        self.persist()

    def _show_mode_devices(self):
        if not hasattr(self, "mode"):
            return
        want_loopback = self.mode.get() != "input"
        self.devices = [
            d for d in getattr(self, "all_devices", []) if bool(d[2]) == want_loopback
        ]
        self.device_combo["values"] = [d[0] for d in self.devices]
        preferred = self.settings.get("audio_devices_by_mode", {}).get(
            self.mode.get())
        if not preferred:
            saved = self.settings.get("audio_device")
            if isinstance(saved, dict) and saved.get("loopback") is want_loopback:
                preferred = saved
        chosen = find_saved_device_index(self.devices, preferred)
        label = "PC 출력" if want_loopback else "마이크 입력"
        if self.devices:
            self.device_combo.current(chosen if chosen is not None else 0)
            self.status.set(
                f"{label} 모드 · 장치 선택: {self.devices[self.device_combo.current()][3]}"
            )
        else:
            self.device_combo.set("")
            self.status.set(f"{label} 장치를 찾을 수 없습니다. Windows 오디오 설정을 확인하세요.")

    def refresh(self):
        # Keep a stable name so Bluetooth and virtual device index changes do not
        # silently switch the capture source. Use the currently active output
        # as the first/default option for new users.
        old_name = None
        old_loopback = None
        if self.devices and self.device_combo.current() >= 0:
            old = self.devices[self.device_combo.current()]
            old_name = old[3] if len(old) > 3 else None
            old_loopback = old[2]
        devices = []
        p = pyaudio.PyAudio()
        try:
            loopbacks = [
                info for info in p.get_loopback_device_info_generator()
                if int(info.get("maxInputChannels", 0)) > 0
            ]
            default_index = None
            try:
                default = p.get_default_wasapi_loopback()
                default_index = int(default["index"])
            except (OSError, LookupError, AttributeError, KeyError, TypeError):
                pass
            loopbacks.sort(key=lambda info: 0 if int(info["index"]) == default_index else 1)
            for info in loopbacks:
                name = str(info["name"])
                is_default = int(info["index"]) == default_index
                label = ("🔊 기본 출력 | " if is_default else "🔊 출력 | ") + name
                devices.append((label, int(info["index"]), True, name))
            for i in range(p.get_device_count()):
                info = p.get_device_info_by_index(i)
                if int(info.get("maxInputChannels", 0)) > 0 and not info.get("isLoopbackDevice", False):
                    name = str(info["name"])
                    devices.append((f"🎤 입력 | {name}", int(info["index"]), False, name))
        except Exception as exc:
            self.status.set(f"오디오 장치 조회 오류: {exc}")
            return
        finally:
            p.terminate()
        if hasattr(self, "mode"):
            self.all_devices = devices
            self._show_mode_devices()
            return
        self.devices = devices
        self.device_combo["values"] = [d[0] for d in devices]
        if not devices:
            self.status.set("오디오 장치를 찾을 수 없습니다. Windows 출력/입력 장치를 확인하세요.")
            return
        # Keep a current in-session selection. Otherwise restore the last
        # working device, which survives EXE restarts and PortAudio reindexing.
        match = next(
            (i for i, device in enumerate(devices) if device[3] == old_name and device[2] == old_loopback),
            None,
        )
        saved = self.settings.get("audio_device")
        saved_index = find_saved_device_index(devices, saved)
        # A persisted choice has priority over a temporary/default selection.
        chosen = saved_index if saved_index is not None else match
        self.device_combo.current(chosen if chosen is not None else 0)
        if chosen is None:
            self.status.set(
                f"기본 오디오 장치 선택: {devices[0][3]} · "
                "번역 시작 시 바로 연결합니다. 소리가 없으면 '소리 찾기'로 확인하세요."
            )
        else:
            self.status.set(f"오디오 장치 복원 완료: {devices[chosen][3]}")

    def scan_audio(self, auto_start=False):
        """Search actual playback loopbacks; optionally start after detection."""
        if self.running:
            messagebox.showinfo("오디오 검사", "번역을 중지한 뒤 소리 찾기를 실행해 주세요.")
            return
        if self._audio_scan_busy:
            return
        if not self.devices:
            messagebox.showerror("오디오 검사", "오디오 장치를 먼저 새로고침해 주세요.")
            return
        selected_idx = self.device_combo.current()
        if selected_idx < 0:
            return
        selected = self.devices[selected_idx]
        self._audio_scan_busy = True
        self._auto_start_pending = bool(auto_start)
        if auto_start:
            self.status.set("오디오 자동 감지 중 · 영상 소리가 나는 출력 장치를 찾는 중...")
        else:
            self.status.set("오디오 신호 검사 중 · 유튜브 영상을 소리와 함께 재생해 주세요...")
        devices = list(self.devices)

        def worker():
            try:
                from streaming_pipeline import find_active_loopback, probe_with_timeout
                if selected[2]:
                    results = find_active_loopback(
                        devices, seconds=1.0, stop_on_signal=bool(auto_start),
                        progress=lambda i, count, label: self.events.put(
                            ("status", f"오디오 검사 중 ({i}/{count}) · {label}")
                        ),
                    )
                else:
                    self.events.put(("status", "선택한 마이크 신호 확인 중..."))
                    result = probe_with_timeout(selected, seconds=1.5, timeout=3.5)
                    results = [{"device": selected, **result}]
                self.events.put(("scan_completed", results))
            except Exception as exc:
                self.events.put(("scan_failed", str(exc)))

        threading.Thread(target=worker, name="AudioSignalProbe", daemon=True).start()

    def use_detected_audio_and_start(self, results):
        """Pick a proven playback source, persist it, then start translation."""
        best = find_strongest_audio(results)
        if best is None:
            self.status.set("오디오 자동 감지 실패 · 재생 중인 영상 소리가 감지되지 않았습니다.")
            messagebox.showwarning(
                "오디오 자동 감지",
                "소리가 감지되지 않았습니다. 영상을 재생하고 Windows 출력 장치를 확인해 주세요.\n"
                "필요하면 '소리 찾기'에서 검사 결과를 볼 수 있습니다.",
            )
            return
        index = next(
            (i for i, device in enumerate(self.devices) if device == best["device"]),
            None,
        )
        if index is None:
            self.status.set("출력 장치 목록이 바뀌었습니다. 새로고침 후 다시 시도하세요.")
            return
        self.device_combo.current(index)
        self.remember_selected_device()
        self.status.set(
            f"오디오 자동 감지 완료: {best['device'][3]} "
            "· 이 장치를 다음 실행에도 사용합니다."
        )
        self.root.after(50, self.start)

    def show_audio_scan(self, results):
        """Never automatically switch audio sources without confirmation."""
        if not results:
            messagebox.showinfo("오디오 검사", "검사할 오디오 장치가 없습니다.")
            return
        lines = []
        best = None
        for item in results:
            label = item["device"][0]
            if "error" in item:
                lines.append(f"· {label}: {item['error']}")
                continue
            if item.get("warning"):
                lines.append(f"· {label}: {item['warning']}")
                continue
            rms = float(item["rms"])
            db = 20.0 * math.log10(max(rms, 1e-7))
            lines.append(f"· {label}: {db:.0f} dBFS")
            if best is None or rms > best["rms"]:
                best = item
        best = find_strongest_audio(results)
        playing = best is not None
        details = "\n".join(lines[:12])
        if not playing:
            self.status.set("오디오 검사 완료 · 소리 신호가 감지되지 않았습니다.")
            messagebox.showwarning(
                "오디오 검사",
                "현재 선택 가능한 장치에서 뚜렷한 소리를 감지하지 못했습니다.\n"
                "유튜브를 재생한 채 Windows 볼륨 믹서에서 Chrome 출력 장치를 확인해 주세요.\n\n"
                + details,
            )
            return
        best_name = best["device"][3] if len(best["device"]) > 3 else best["device"][0]
        self.status.set(f"오디오 검사 완료 · 신호 감지: {best_name}")
        current = self.device_combo.current()
        current_device = self.devices[current] if current >= 0 else None
        if current_device != best["device"]:
            if messagebox.askyesno(
                "오디오 장치 추천",
                f"가장 큰 소리 신호가 감지된 장치:\n{best_name}\n\n"
                f"이 장치로 변경할까요?\n\n{details}",
            ):
                match = next(
                    (i for i, item in enumerate(self.devices) if item == best["device"]),
                    None,
                )
                if match is not None:
                    self.device_combo.current(match)
                    self.remember_selected_device()
                    self.status.set(f"오디오 장치 저장 완료: {best_name} · 다음 실행부터 자동 선택합니다.")
        else:
            self.remember_selected_device()
            messagebox.showinfo(
                "오디오 검사",
                f"선택한 장치에서 소리를 감지했습니다.\n"
                "이제 번역 시작을 눌러주세요.\n\n" + details,
            )

    def choose_hymt_server(self):
        if self.running or self._hym_install_busy or self.summary_running or self._translation_compare_busy:
            messagebox.showinfo("Hy-MT 실행기", "번역과 설치를 중지한 뒤 실행기를 지정하세요.")
            return
        path = filedialog.askopenfilename(
            parent=self.root, title="llama.cpp 실행기 선택 (llama-server.exe)",
            filetypes=[("llama-server.exe", "llama-server.exe"), ("Windows 실행기", "*.exe")]
        )
        if not path:
            return
        if Path(path).name.lower() != "llama-server.exe":
            messagebox.showerror("Hy-MT2 실행기", "공식 llama-server.exe를 선택해야 합니다.")
            return
        version = self._selected_hym_version()
        self.settings["hym3_server" if version == "Hy-MT3" else "hym_server"] = path
        self.persist()
        self.status.set(f"{version} 실행기 경로 저장 완료. 모델이 없다면 설치를 진행하세요.")

    def show_hymt_install_error(self):
        folder, _ = hym_config(self.settings, self._selected_hym_version())
        file = folder / "install_error.log"
        if not file.is_file():
            messagebox.showinfo(
                "Hy-MT2 설치 진단",
                "저장된 설치 오류가 없습니다. 먼저 '선택 모델 설치'를 눌러주세요."
            )
            return
        try:
            contents = file.read_text(encoding="utf-8")[-3500:]
            messagebox.showerror(
                f"{self._selected_hym_version()} 설치 오류 상세",
                contents + "\n\n오류 기록 위치: " + str(file)
            )
        except OSError as exc:
            messagebox.showerror("Hy-MT2 설치 진단", str(exc))

    def install_hymt(self):
        if self.running or self.summary_running or self._translation_compare_busy:
            messagebox.showinfo("Hy-MT2 설치", "번역을 중지한 후 모델을 설치하세요.")
            return
        if self._hym_install_busy:
            return
        version = self._selected_hym_version()
        folder, server_path = hym_config(self.settings, version)
        size = "약 1.35GB" if version == "Hy-MT3" else "약 1.1GB"
        if not messagebox.askyesno(
            f"{version} 무료 모델 설치",
            f"{version} Q4_K_M 모델({size})과 공식 llama.cpp Windows CPU 실행기를 "
            "사용자 PC에 다운로드합니다.\n"
            "외부 서버로 음성을 전송하지 않으며, 처음 설치할 때만 인터넷이 필요합니다.\n\n"
            "지금 다운로드할까요?",
        ):
            return
        self._hym_install_busy = True
        self._hym_install_cancel.clear()
        self.hym_install_btn.config(state="disabled")
        self.status.set(f"{version} 설치를 시작합니다...")
        self._installing_hym_version = version

        def install_task():
            stage = ["설치 준비"]
            def on_progress(message):
                stage[0] = message
                self.events.put(("hym_progress", message))
            try:
                from streaming_pipeline import setup_hym
                setup_hym(
                    folder,
                    progress=on_progress,
                    custom_path=server_path,
                    cancel=self._hym_install_cancel,
                    model_version=version,
                )
                (folder / "install_error.log").unlink(missing_ok=True)
                self.events.put(("hym_installed", version))
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "install_error.log").write_text(
                        f"단계: {stage[0]}\n오류: {detail}\n"
                        "재시도 시 기존 다운로드 파일은 유지됩니다.\n",
                        encoding="utf-8"
                    )
                except OSError:
                    pass
                self.events.put(("hym_install_error", detail))

        threading.Thread(
            target=install_task, name="HyMT2Installer", daemon=True
        ).start()

    def set_meeting_mode(self, event=None):
        self.settings["meeting_mode"] = self.meeting_mode.get()
        self.persist()
        self.status.set("번역 모드 저장 완료 · 다음 세션부터 적용")

    def edit_terms(self):
        from streaming_pipeline import parse_terms
        dialog = tk.Toplevel(self.root)
        dialog.title("사용자 용어 사전")
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(dialog, text="한 줄에 하나씩 입력하세요. 예) App Connector = 앱 커넥터\n"
                  "영문 표기 유지 예) ZPA = ZPA   ·   다음 세션부터 적용").pack(padx=14, pady=10)
        editor = tk.Text(dialog, width=54, height=14, wrap="none")
        editor.pack(fill="both", expand=True, padx=14)
        editor.insert("1.0", "\n".join(f"{k} = {v}" for k, v in self.settings.get("user_terms", {}).items()))

        def save():
            old = self.settings.get("user_terms", {})
            try:
                self.settings["user_terms"] = parse_terms(editor.get("1.0", "end"))
                self.persist()
            except (ValueError, OSError) as exc:
                self.settings["user_terms"] = old
                messagebox.showerror("저장 오류", str(exc), parent=dialog)
                return
            dialog.destroy()

        ttk.Button(dialog, text="저장", command=save).pack(pady=10)

    def configure_google_key(self):
        if self.running:
            messagebox.showinfo("Google API 키", "번역을 중지한 후 API 키를 설정하세요.")
            return
        key = simpledialog.askstring(
            "Google Cloud Translation API 키",
            "Google Cloud Translation Basic(v2) API 키를 입력하세요.\n"
            "이 키는 Windows 사용자 계정으로 암호화 저장되며 GitHub에 올라가지 않습니다.\n"
            "빈 값으로 저장하면 기존 키가 삭제됩니다.",
            parent=self.root, show="*",
        )
        if key is None:
            return
        try:
            if key.strip():
                store_google_key(key)
                messagebox.showinfo("Google API 키", "API 키를 Windows에 암호화 저장했습니다.")
            else:
                GOOGLE_KEY_FILE.unlink(missing_ok=True)
                messagebox.showinfo("Google API 키", "저장된 API 키를 삭제했습니다.")
        except Exception as exc:
            messagebox.showerror("Google API 키", f"키 저장 실패: {exc}")

    @staticmethod
    def _effective_asr_model(requested):
        """Never download a heavier ASR model merely because the user pressed Start.

        Live throughput already controls decoding effort from the audio backlog;
        switching model weights mid-conversation would stall subtitles.
        """
        return requested if requested in ("tiny", "base", "small", "medium") else "base"

    def _recognition_options(self):
        """Resolve once per session; never change model weights mid-capture.

        Quality uses more audio context and a stronger recognizer. Explicit
        advanced model choices still win, including on low-powered CPUs.
        """
        requested = self.model.get()
        profile = getattr(self, "asr_profile", None)
        quality = profile is not None and profile.get() == "품질 우선"
        model_name = "small" if quality and requested == "auto" else self._effective_asr_model(requested)
        seconds = max(5, int(self.seconds.get())) if quality else int(self.seconds.get())
        return model_name, seconds

    def compare_translation_profiles(self):
        """Compare old/new prompts on the same local model, outside live capture."""
        if (self.running or self.summary_running or self._hym_install_busy
                or self._translation_compare_busy):
            messagebox.showinfo("번역 비교", "번역, 요약 또는 모델 설치를 마친 뒤 실행해 주세요.")
            return
        from streaming_pipeline import HyMT2Backend, hym_ready
        versions = []
        for version in ("Hy-MT2", "Hy-MT3"):
            folder, server_path = hym_config(self.settings, version)
            if hym_ready(folder, server_path, model_version=version):
                versions.append((version, folder, server_path))
        if not versions:
            messagebox.showinfo("번역 비교", "먼저 Hy-MT 모델을 설치해 주세요.")
            return
        sample = simpledialog.askstring(
            "번역 비교", "비교할 영어 또는 일본어 원문을 입력하세요. (최대 500자)",
            initialvalue="Could you check whether the certificate has expired? Sure, let me take a look.",
            parent=self.root,
        )
        if not sample or not sample.strip():
            return
        source = sample.strip()[:500]
        lang = "ja" if self.language.get() == "ja" else "en"
        self._translation_compare_busy = True
        self.status.set("번역 비교 중 · 기존 방식과 개선 방식의 결과 및 시간을 비교합니다.")

        def job():
            lines = ["원문: " + source]
            for version, folder, server_path in versions:
                backend = HyMT2Backend(folder, server_path=server_path, model_version=version)
                backend.user_terms = dict(self.settings.get("user_terms", {}))
                backend.mode = self.settings.get("meeting_mode", "비즈니스")
                try:
                    backend.start(threading.Event(), lambda msg: self.events.put(("status", msg)))
                    for result in backend.compare_translation_profiles([(source, lang)]):
                        label = {"legacy": "기존", "previous": "v0.6.74", "basic": "기본", "style": "v0.13.3", "dialogue": "현재"}.get(result["profile"], result["profile"])
                        if result.get("quality"):
                            check = result["quality"]
                            label += f" · 규칙 점수 {check['score']}/100 " + ", ".join(check["issues"])
                        lines.append(f'{version} {label} ({result["seconds"]:.2f}초)\n{result["translation"]}')
                except Exception as exc:
                    lines.append(f"{version} 비교 실패: {exc}")
                finally:
                    backend.stop()
            self.events.put(("translation_compare_report", "\n\n".join(lines)))

        threading.Thread(target=job, name="LiveTranslatorCompare", daemon=True).start()

    def run_audio_quality_check(self):
        """Replay local media through both ASR paths, then compare installed Hy models."""
        if (self.running or self.summary_running or self._hym_install_busy
                or self._translation_compare_busy or self._model_check_busy):
            messagebox.showinfo("음성 품질 검사", "번역, 요약 또는 설치 작업을 마친 뒤 실행해 주세요.")
            return
        if self.language.get() != "en":
            messagebox.showinfo("음성 품질 검사", "현재 시간 기반 음성 검사는 영어 원본을 지원합니다.")
            return
        source = filedialog.askopenfilename(parent=self.root, title="검사할 로컬 영어 녹음 파일",
            filetypes=[("음성 및 영상", "*.wav *.mp3 *.m4a *.ogg *.flac *.mp4 *.webm"), ("모든 파일", "*.*")])
        if not source:
            return
        source = Path(source)
        try:
            if source.stat().st_size > 100_000_000:
                raise ValueError("100MB 이하, 최대 15분의 녹음 파일을 선택하세요.")
        except (OSError, ValueError) as exc:
            messagebox.showerror("음성 품질 검사", str(exc))
            return
        ref_path = filedialog.askopenfilename(parent=self.root,
            title="선택: 동일 녹음의 영어 정답 대본 TXT (없으면 취소)",
            filetypes=[("텍스트 파일", "*.txt")])
        try:
            reference = ""
            if ref_path:
                ref = Path(ref_path)
                if ref.stat().st_size > 150_000:
                    raise ValueError("정답 대본은 150KB 이하 TXT 파일을 선택하세요.")
                reference = ref.read_text(encoding="utf-8-sig")
                if len(reference.split()) > 4000:
                    raise ValueError("정답 대본은 4,000단어 이하로 제한합니다.")
        except (OSError, ValueError, UnicodeError) as exc:
            messagebox.showerror("음성 품질 검사", str(exc))
            return
        model_name, seconds = self._recognition_options()
        settings = dict(self.settings)
        if not messagebox.askyesno("음성 품질 검사",
                f"Whisper {model_name}으로 동일 파일의 기존/신규 인식 경로를 비교합니다.\n"
                "설치된 Hy-MT2/Hy-MT3 모델로 신규 원문을 번역해 결과와 시간을 기록할까요?\n"
                "녹음과 결과는 PC에만 저장됩니다. 선택한 Whisper 모델이 없다면 최초 다운로드가 필요합니다.\n"
                "실시간 장치/동시 부하 검사가 아닌 순차 오프라인 검사입니다."):
            return
        self._translation_compare_busy = True
        self.status.set("음성 품질 검사 준비 중...")

        def job():
            try:
                from faster_whisper import WhisperModel
                from streaming_pipeline import (decode_local_audio, replay_recognition, HyMT2Backend, hym_ready,
                    split_dialogue_units, _split_long_english_batch, quality_check, normalize_names)
                audio = decode_local_audio(str(source), max_seconds=900)
                if not 0 < len(audio) <= 15 * 60 * 16000:
                    raise ValueError("녹음 길이는 최대 15분입니다.")
                local_model = APP_DIR / "models" / model_name
                path = str(local_model) if all((local_model / name).is_file()
                    for name in ("model.bin", "config.json", "tokenizer.json")) else model_name
                if self._cached_model is not None and self._cached_model_key != path:
                    self._cached_model = None
                    self._cached_model_key = None
                if self._cached_model is None:
                    self.events.put(("status", f"검사용 Whisper {model_name} 불러오는 중..."))
                    self._cached_model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=6)
                    self._cached_model_key = path
                model = self._cached_model
                results = []
                for timed in (False, True):
                    results.append(replay_recognition(audio, model, seconds, timed=timed,
                        reference=reference, progress=lambda msg: self.events.put(("status", msg))))
                report = {"version": updater.current_version(), "asr_model": model_name,
                          "capture_seconds": seconds, "audio_file": source.name,
                          "asr": results, "translation": [],
                          "note": "Sequential offline replay; no live queue or concurrent load. WER only if reference supplied; translation quality requires human review."}
                # The same finalized input is used for each engine. Keep only
                # one llama-server alive at a time and record failures honestly.
                names = set()
                inputs = [normalize_names(turn, names) for text in results[-1]["translation_inputs"]
                    for unit in _split_long_english_batch(text)
                    for turn in split_dialogue_units(unit)]
                for version in ("Hy-MT2", "Hy-MT3"):
                    folder, server_path = hym_config(settings, version)
                    try:
                        ready = hym_ready(folder, server_path, model_version=version)
                    except Exception as exc:
                        report["translation"].append({"model": version, "error": str(exc)})
                        continue
                    if not ready:
                        report["translation"].append({"model": version, "skipped": "not installed"})
                        continue
                    backend = HyMT2Backend(folder, server_path=server_path, model_version=version)
                    rows = []
                    backend.user_terms = dict(settings.get("user_terms", {}))
                    backend.mode = settings.get("meeting_mode", "비즈니스")
                    try:
                        backend.start(threading.Event(), lambda msg: self.events.put(("status", msg)))
                        for i, text in enumerate(inputs, 1):
                            self.events.put(("status", f"{version} 번역 품질 검사 · {i}/{len(inputs)}"))
                            started = time.monotonic()
                            translation = backend.translate_final(text, "en", can_review=lambda: True,
                                previous_source="\n".join(inputs[max(0, i-6):i-1])[-480:])
                            check = quality_check(text, translation, backend.user_terms)
                            if translation.startswith("⚠"):
                                check = {"score": 0, "issues": [translation.partition(" · ")[0]]}
                            rows.append({"source": text, "korean": translation, "quality": check,
                                         "seconds": round(time.monotonic()-started, 3)})
                        report["translation"].append({"model": version, "rows": rows,
                            "score": round(sum(row["quality"]["score"] for row in rows)/len(rows), 1) if rows else None,
                            "seconds": round(sum(row["seconds"] for row in rows), 3)})
                    except Exception as exc:
                        report["translation"].append({"model": version, "rows": rows, "error": str(exc)})
                    finally:
                        backend.stop()
                directory = APP_DIR / "quality_reports"
                directory.mkdir(parents=True, exist_ok=True)
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                report_path = directory / f"quality_{stamp}.json"
                report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                lines = ["동일 녹음, 동일 Whisper 모델로 비교한 순차 검사 결과"]
                for result in results:
                    wer = result["wer"]
                    label = "신규 시간 기반" if result["path"] == "timed" else "기존 방식"
                    lines.append(f"{label}: 인식 {result['compute_seconds']:.2f}초 / RTF {result['compute_rtf']:.3f}"
                        + (f" / WER {wer['wer']*100:.1f}%" if wer else " / 정답 대본 없음"))
                for item in report["translation"]:
                    lines.append(f"{item['model']}: " + (
                        f"실패 · {item['error']}" if "error" in item else
                        "미설치" if "skipped" in item else f"번역 {item['seconds']:.2f}초 · 규칙 점수 {item.get('score')} / 100"))
                lines.append("번역 품질 우열 및 실제 회의 지연은 이 수치만으로 판단할 수 없습니다.")
                self.events.put(("audio_quality_report", ("\n".join(lines), str(report_path))))
            except Exception as exc:
                self.events.put(("audio_quality_error", f"{type(exc).__name__}: {exc}"))

        threading.Thread(target=job, name="AudioQualityCheck", daemon=True).start()

    def diagnose_models(self):
        """Check selected speech and translation models without downloading new ones."""
        if self.running:
            messagebox.showinfo(
                "모델 진단",
                "번역 중입니다. Whisper 모델은 이미 로드됐습니다.\n"
                "먼저 중지하면 Argos 모델도 검사할 수 있습니다.",
            )
            return
        if self._model_check_busy:
            return
        self._model_check_busy = True
        model_name, _ = self._recognition_options()
        lang = self.language.get()
        engine = self.engine.get()
        version = self._selected_hym_version()
        folder, server_path = hym_config(self.settings, version)
        self.status.set("모델 진단 중 · 새 모델을 다운로드하지 않습니다...")

        def job():
            notes = []
            try:
                local = APP_DIR / "models" / model_name
                files = ("model.bin", "config.json", "tokenizer.json")
                complete = all((local / filename).is_file() for filename in files)
                if self._cached_model is not None and self._cached_model_key:
                    notes.append("Whisper: 이 프로그램에서 로드에 성공한 모델이 있습니다 (정상)")
                elif complete:
                    notes.append(f"Whisper {model_name}: 로컬 파일 확인됨. 실제 로딩은 번역 시작 시 검증")
                else:
                    notes.append(
                        f"Whisper {model_name}: 별도 모델 폴더에는 없음. "
                        "Hugging Face 캐시에 있을 수 있으므로 미설치로 단정할 수 없습니다."
                    )
                if engine == "hymt":
                    from streaming_pipeline import hym_ready
                    if hym_ready(folder, server_path, model_version=version):
                        notes.append(f"{version}: GGUF 모델과 llama.cpp 실행기 파일 확인됨. "
                                     "실제 실행은 번역 시작 시 검증합니다.")
                    else:
                        notes.append(f"{version}: 모델 또는 실행기 미설치 · "
                                     "'선택 모델 설치'를 눌러 설치하세요.")
                    self.events.put(("model_report", "\n".join(notes)))
                    return
                if engine == "google":
                    notes.append("Google Cloud: 온라인 번역 모드 · "
                                 "로컬 번역 모델이 필요하지 않습니다.")
                    self.events.put(("model_report", "\n".join(notes)))
                    return
                import argostranslate.translate
                if lang == "ko":
                    notes.append("Argos: 원본 언어가 한국어이므로 번역 모델이 필요하지 않습니다.")
                else:
                    for source in (("en", "ja") if lang == "auto" else (lang,)):
                        try:
                            translator = argostranslate.translate.get_translation_from_codes(source, "ko")
                            if translator is None:
                                notes.append(f"Argos {source}→ko: 미설치 또는 인식 불가. 모델 설치 버튼을 사용하세요.")
                                continue
                            test_phrase = "Hello." if source == "en" else "こんにちは。"
                            translated = translator.translate(test_phrase)
                            if not isinstance(translated, str) or not translated.strip():
                                raise RuntimeError("번역 결과가 비어 있습니다.")
                            notes.append(f"Argos {source}→ko: 테스트 번역 성공 · {translated.strip()[:80]}")
                        except Exception as exc:
                            notes.append(f"Argos {source}→ko: 번역 실패 · {type(exc).__name__}: {exc}")
            except Exception as exc:
                notes.append(f"모델 진단 실패 · {type(exc).__name__}: {exc}")
            finally:
                self.events.put(("model_report", "\n".join(notes)))

        threading.Thread(target=job, daemon=True, name="ModelDiagnostic").start()

    def install_pack(self, lang):
        if self.running:
            messagebox.showwarning("번역 중", "먼저 번역을 중지하세요.")
            return
        self.status.set(f"{lang}→ko 언어 모델 설치 중...")
        def task():
            try:
                import argostranslate.package
                available = argostranslate.package.get_available_packages()
                chosen = next(p for p in available if p.from_code == lang and p.to_code == "ko")
                path = chosen.download()
                argostranslate.package.install_from_path(path)
                self.events.put(("status", f"{lang}→ko 번역 모델 설치 완료"))
            except Exception as exc:
                self.events.put(("job_error", f"모델 설치 실패: {exc}"))
        threading.Thread(target=task, daemon=True).start()

    def start(self):
        if self.running:
            return
        if getattr(self, "_translation_compare_busy", False):
            messagebox.showinfo("번역 비교", "비교 작업이 끝난 뒤 번역을 시작해 주세요.")
            return
        if getattr(self, "summary_running", False):
            messagebox.showinfo(
                "AI 회의 요약", "이전 회의의 AI 요약이 끝난 뒤 새 번역을 시작해 주세요."
            )
            return
        if not self.devices or self.device_combo.current() < 0:
            # The Windows playback device can appear just after startup.
            # Retry enumeration once rather than requiring a manual refresh.
            self.refresh()
        if not self.devices or self.device_combo.current() < 0:
            messagebox.showerror("오디오", "사용 가능한 오디오 장치가 없습니다. Windows 출력 장치를 확인하세요.")
            return
        selected = self.devices[self.device_combo.current()]
        if self._audio_scan_busy:
            messagebox.showinfo("오디오 검사", "진행 중인 소리 찾기가 끝난 뒤 번역을 시작해 주세요.")
            return
        # Never gate the first translation on a 1-second loudness probe:
        # the playback may still be silent when the user clicks Start.
        # Capture the selected default/saved output immediately and wait for
        # audio in the normal loop. '소리 찾기' remains a manual diagnostic.
        engine = self.engine.get()
        if engine not in ("argos", "google", "hymt"):
            messagebox.showerror("번역 엔진", "번역 엔진을 선택하세요.")
            return
        api_key = None
        version = self._selected_hym_version()
        folder, server_path = hym_config(self.settings, version)
        if engine == "hymt":
            if self._hym_install_busy:
                messagebox.showinfo("Hy-MT2", "모델 설치가 끝나면 번역을 시작하세요.")
                return
            try:
                from streaming_pipeline import hym_ready
                installed = hym_ready(folder, server_path, model_version=version)
            except Exception as exc:
                messagebox.showerror("Hy-MT2", f"설치 상태 확인 실패: {exc}")
                return
            if not installed:
                messagebox.showinfo(
                    f"{version} 설치 필요",
                    f"{version} 모델 또는 llama.cpp 실행기가 설치되지 않았습니다. "
                    "'선택 모델 설치'를 눌러 설치한 후 다시 시작하세요.",
                )
                return
        if engine == "google":
            try:
                api_key = read_google_key()
            except Exception:
                messagebox.showerror("Google API 키", "저장된 API 키를 읽을 수 없습니다. 다시 등록하세요.")
                return
            if not api_key:
                messagebox.showinfo("Google API 키", "먼저 'Google API 키 설정'에서 본인 Google Cloud API 키를 등록하세요.")
                return
            if not messagebox.askyesno("온라인 번역 확인",
                "Google Cloud로 인식된 음성의 텍스트가 전송됩니다.\n"
                "결제 계정의 API 요금이 발생할 수 있습니다.\n"
                "회사 보안 정책 및 녹음 동의 여부를 확인했나요?"):
                return
        # Starting confirms the visible source, so future launches restore it
        # even if it was the Windows default on this very first run.
        self.remember_selected_device()
        if hasattr(self, "conversation"):
            self._saved_rows = {}
            self.conversation.reset()
            self.conversation.pending.configure(text="화자 추정 중 · 짧은 발화는 미확인으로 표시됩니다")
        if hasattr(self,"conversation"):
            self._voice_options = (self.conversation.limit.get(),self.conversation.ai.get())
        self.session_started_at = datetime.datetime.now()
        self._saved_rows = {}
        self.session_record_path = None
        self.session_summary_path = None
        self.session_ko_lines = []
        self.session_engine = engine
        self.session_hym_version = version
        self.session_language = self.language.get()
        self.session_refine = self.refine.get() if hasattr(self,"refine") else False
        if hasattr(self,"final_lines"):
            self.final_lines.clear()
            if getattr(self,"final_window",None) is not None and self.final_window.winfo_exists():
                self.final_window.destroy()
            self.final_status = ("녹음 종료 후 재번역합니다." if engine=="hymt" and self.session_refine
                                 else "Hy-MT 엔진과 종료 후 재번역을 선택하세요.")
        self.session_keep_korean = self.keep_korean.get() if hasattr(self,"keep_korean") else True
        self.user_stopped = False
        self.session_failure = ""
        self.session_notice = ""
        self.stop_signal = threading.Event()
        self.running = True
        self.set_live_indicator("running")
        self.audio_meter.set(0)
        self.audio_state.set("입력 신호: 연결 대기 중...")
        self.last_audio_meter_at = None
        self.capture_started_at = None
        self.last_original_at = None
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status.set("음성 인식 모델을 초기화하는 중...")
        model_name, capture_seconds = self._recognition_options()
        if hasattr(self, "profile_combo"):
            self.profile_combo.config(state="disabled")
        profile = getattr(self, "asr_profile", None)
        quality_priority = profile is not None and profile.get() == "품질 우선"
        self.worker = threading.Thread(
            target=self.capture_and_translate,
            args=(selected, self.language.get(), model_name, capture_seconds, engine, api_key),
            kwargs={"quality_priority": quality_priority},
            daemon=True,
        )
        self.worker.start()
        self._set_setup_collapsed(True)

    def end_problem(self, diagnostics):
        if self.session_failure:
            return "실시간 번역 중단 · "+self.session_failure
        if not self.user_stopped:
            return "예기치 않은 종료 · 자동 최종 번역을 보류했습니다."
        if self.conversation.queued:
            return f"번역 미처리 {len(self.conversation.queued)}건 · 원문 확인 필요"
        if not diagnostics:
            return "녹음 시작 전 중지"
        return ""

    def stop(self):
        if not self.running:
            return
        self.user_stopped = True
        self.stop_signal.set()
        self.set_live_indicator("stopping")
        self.stop_btn.config(state="disabled")
        self.status.set("음성 수집을 중지하고 남은 음성과 번역을 처리하는 중...")

    def capture_and_translate(self, selected, language, model_name, seconds, engine, api_key,
                              *, quality_priority=False):
        hy_backend = None
        diagnostics = None
        try:
            from faster_whisper import WhisperModel
            if engine == "argos":
                import argostranslate.translate
            from streaming_pipeline import run_stream, HyMT2Backend

            local_model = APP_DIR / "models" / model_name
            path = str(local_model) if all(
                (local_model / name).is_file()
                for name in ("model.bin", "config.json", "tokenizer.json")
            ) else model_name
            if self._cached_model is None or self._cached_model_key != path:
                # Release the old model before allocating the next one.
                self._cached_model = None
                self._cached_model_key = None
                self.events.put(("model_loading", (model_name, path == model_name)))
                loaded_model = WhisperModel(
                    path, device="cpu", compute_type="int8", cpu_threads=6
                )
                self._cached_model = loaded_model
                self._cached_model_key = path
            self.events.put(("model_loaded", model_name))
            if self.stop_signal.is_set():
                return
            translators = {}
            if engine == "hymt":
                hy_backend = HyMT2Backend(
                    *hym_config(self.settings, getattr(self, "session_hym_version", "Hy-MT2")),
                    model_version=getattr(self, "session_hym_version", "Hy-MT2")
                )
                hy_backend.user_terms = dict(self.settings.get("user_terms", {}))
                hy_backend.mode = self.settings.get("meeting_mode", "비즈니스")
                hy_backend.start(
                    self.stop_signal,
                    lambda msg: self.events.put(("status", msg)),
                )

            def translate_cached(original, lang):
                if engine == "google":
                    return google_translate_text(original, lang, api_key)
                if engine == "hymt":
                    return hy_backend.translate(original, lang)
                if lang not in translators:
                    translator = argostranslate.translate.get_translation_from_codes(lang, "ko")
                    if translator is None:
                        raise RuntimeError(f"{lang}→ko 번역 모델이 없습니다. 먼저 설치해 주세요.")
                    translators[lang] = translator
                candidate = translators[lang].translate(original)
                return guard_argos_quantity(original, candidate)

            from streaming_pipeline import SessionVoices, SpeakerEncoder
            limit,enabled = getattr(self,"_voice_options",("자동", True))
            encoder = None
            state = "기본 음성 추정"
            if enabled:
                try:
                    encoder = SpeakerEncoder(APP_DIR/"voices")
                    state = "WeSpeaker · 로컬 AI"
                except Exception as exc:
                    state += " · "+str(exc)[:80]
            self.events.put(("voice_info",state))
            voices = SessionVoices(8 if limit=="자동" else int(limit),encoder,
                                   lambda text:self.events.put(("voice_info",text)))
            skipped_audio, skipped_translation = run_stream(
                speaker_engine=voices,
                korean_passthrough=getattr(self,"session_keep_korean", True),
                selected=selected,
                interval_seconds=seconds,
                language=language,
                model=self._cached_model,
                translate=translate_cached,
                translate_final=hy_backend.translate_final if hy_backend is not None else None,
                split_dialogue=True,
                quality_mode=(engine in ("argos", "hymt")),
                quality_priority=quality_priority,
                emit_status=lambda status: self.events.put(
                    ("error" if status.startswith("오디오 캡처 오류:") else "status", status)
                ),
                emit_error=lambda message: self.events.put(("error", message)),
                emit_audio_level=lambda rms, peak: self.events.put(("audio_level", (rms, peak))),
                emit_stage=lambda kind,value:self.events.put(("stage",(kind,value))),
                emit_original=lambda original: self.events.put(("original", original)),
                emit_result=lambda original, translated: self.events.put(("result", (original, translated))),
                emit_preview=(lambda translated: self.events.put(("preview", translated)))
                if engine in ("hymt", "argos") else None,
                stop_event=self.stop_signal,
            )
            if skipped_audio or skipped_translation:
                self.events.put(("partial_loss",f"일부 누락 · 음성 {skipped_audio}개 · 번역 {skipped_translation}개"))
            self.events.put(("speaker_review", voices.reconciliation()))
            diagnostics = (
                f"Whisper {model_name} · 기본 구간 {seconds}초 · "
                f"처리 중 건너뛴 음성 {skipped_audio}개 · 번역 {skipped_translation}개"
            )
        except Exception as exc:
            self.events.put(("error", str(exc)))
        finally:
            if hy_backend is not None:
                try:
                    hy_backend.stop()
                except Exception:
                    pass
            self.events.put(("ended", diagnostics))

    def check_update(self):
        if self.running:
            messagebox.showinfo("업데이트", "번역을 중지한 후 업데이트해 주세요.")
            return
        self.status.set("GitHub에서 최신 업데이트 확인 중...")
        def job():
            try:
                info = updater.find_update()
                self.events.put(("update_found", info))
            except Exception as exc:
                self.events.put(("job_error", f"업데이트 확인 실패: {exc}"))
        threading.Thread(target=job, name="UpdateCheck", daemon=True).start()

    def apply_update(self, info):
        if getattr(self, "_translation_compare_busy", False):
            messagebox.showinfo("업데이트", "품질 검사가 끝난 뒤 업데이트하세요.")
            return
        self.status.set(f"v{info['version']} 코드 다운로드 및 검증 중...")
        def job():
            try:
                version = updater.install_update(info)
                self.events.put(("update_ready", version))
            except Exception as exc:
                self.events.put(("job_error", f"업데이트 적용 실패: {exc}"))
        threading.Thread(target=job, name="UpdateInstall", daemon=True).start()

    def restart_app(self):
        try:
            if getattr(sys, "frozen", False):
                command = [sys.executable]
                working = str(Path(sys.executable).parent)
            else:
                command = [sys.executable, str(Path(__file__).resolve().parent / "launcher.py")]
                working = str(Path(__file__).resolve().parent)
            env = os.environ.copy()
            env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
            subprocess.Popen(command, cwd=working, env=env)
            self.root.destroy()
        except Exception as exc:
            messagebox.showerror("재시작 오류", str(exc))

    def consume(self):
        """Show queued results. One failed update must never stop the captions."""
        try:
            while True:
                try:
                    kind, data = self.events.get_nowait()
                except queue.Empty:
                    break
                try:
                    self.handle_event(kind, data)
                except Exception as exc:
                    self.event_failed(kind, exc)
            try:
                self.show_waiting_state()
            except Exception as exc:
                self.event_failed("waiting_state", exc)
        finally:
            try:
                self.root.after(100, self.consume)
            except tk.TclError:
                pass  # The window was closed.

    def event_failed(self, kind, exc):
        """Release the finished job, so its buttons work again, and log the cause."""
        if kind == "ended":
            self.running = False
        elif kind in ("refine_done", "summary_complete", "summary_error"):
            self.summary_running = False
        elif kind in ("line_done", "translation_compare_report", "audio_quality_report", "audio_quality_error"):
            self._translation_compare_busy = False
        try:
            path = APP_DIR / "ui_errors.log"
            mode = "w" if path.exists() and path.stat().st_size > 200_000 else "a"
            with path.open(mode, encoding="utf-8") as handle:
                handle.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {kind}\n"
                             + "".join(traceback.format_exception(exc)) + "\n")
        except OSError:
            pass
        try:
            if kind == "ended":
                self.set_live_indicator("idle")
                self.start_btn.config(state="normal")
                self.stop_btn.config(state="disabled")
                self.profile_combo.config(state="readonly")
            self.status.set(f"화면 표시 오류 · 자막은 계속됩니다 · {type(exc).__name__}: {str(exc)[:120]}")
        except (tk.TclError, AttributeError):
            pass

    def handle_event(self, kind, data):
        if kind == "status":
            self.status.set(data)
            if data.startswith("오디오 연결 완료:"):
                self.capture_started_at = time.monotonic()
        elif kind == "hym_progress":
            self.status.set(data)
        elif kind == "hym_installed":
            self._hym_install_busy = False
            self.hym_install_btn.config(state="normal")
            self.hym_model.set(data)
            self.engine.set("hymt")
            self.persist()
            self.status.set(f"{data} 설치 완료 · 번역을 시작하세요.")
            messagebox.showinfo(f"{data} 설치", f"설치 완료. {data}로 번역을 시작할 수 있습니다.")
        elif kind == "hym_install_error":
            self._hym_install_busy = False
            self.hym_install_btn.config(state="normal")
            version = getattr(self, "_installing_hym_version", "Hy-MT2")
            self.status.set(f"{version} 설치 실패 · {data[:190]}")
            messagebox.showerror(
                f"{version} 설치 오류",
                data + "\n\n세부 내용은 '설치 오류 확인'에서 다시 볼 수 있습니다."
            )
        elif kind == "scan_completed":
            self._audio_scan_busy = False
            auto = self._auto_start_pending
            self._auto_start_pending = False
            if auto:
                self.use_detected_audio_and_start(data)
            else:
                self.show_audio_scan(data)
        elif kind == "scan_failed":
            self._audio_scan_busy = False
            self._auto_start_pending = False
            self.status.set("오디오 신호 검사 실패")
            messagebox.showerror("오디오 검사 실패", data)
        elif kind == "model_loading":
            model_name, possibly_download = data
            self._model_loading_name = model_name
            self._model_loading_started = time.monotonic()
            self.status.set(
                f"Whisper {model_name} 초기화 중 · "
                + ("첫 사용 시 모델 자동 다운로드가 포함될 수 있습니다. "
                   "PC의 인터넷 연결과 디스크 여유 공간을 확인하세요."
                   if possibly_download else "로컬 모델을 불러오는 중입니다.")
            )
        elif kind == "model_loaded":
            self._model_loading_started = None
            self._model_loading_name = None
            self.status.set(f"Whisper {data} 모델 로드 성공 · 오디오 수집 준비 중...")
        elif kind == "audio_quality_report":
            self._translation_compare_busy = False
            self.status.set("음성 품질 검사 완료")
            summary, report_path = data
            if messagebox.askyesno("음성 품질 검사 완료", summary + "\n\n결과 폴더를 열까요?\n" + report_path):
                try:
                    if os.name == "nt":
                        os.startfile(str(Path(report_path).parent))
                    else:
                        subprocess.Popen(["xdg-open", str(Path(report_path).parent)])
                except OSError as exc:
                    messagebox.showerror("결과 폴더 열기", str(exc))
        elif kind == "audio_quality_error":
            self._translation_compare_busy = False
            self.status.set("음성 품질 검사 실패")
            messagebox.showerror("음성 품질 검사", data)
        elif kind == "translation_compare_report":
            self._translation_compare_busy = False
            self.status.set("번역 비교 완료")
            messagebox.showinfo("Hy-MT 번역 비교", data)
        elif kind == "model_report":
            self._model_check_busy = False
            self.status.set("모델 진단 완료 · 결과 팝업을 확인하세요.")
            messagebox.showinfo("LiveTranslator 모델 진단", data)
        elif kind == "audio_level":
            rms, peak = data
            self.last_audio_meter_at = time.monotonic()
            dbfs = 20 * math.log10(max(float(rms), 1e-7))
            level = max(0, min(100, int((dbfs + 65) / 55 * 100)))
            self.audio_meter.set(level)
            if rms < 0.0005:
                state = "거의 무음 · 소리 출력 장치가 맞는지 확인"
            elif rms < 0.002:
                state = "매우 작은 신호 · Windows 출력 음량 확인"
            else:
                state = "오디오 입력 정상"
            if (rms >= 0.0005 and self.last_original_at is None
                    and self.capture_started_at is not None
                    and time.monotonic() - self.capture_started_at > 15):
                state += " · 음성 인식이 오래 걸림"
            self.audio_state.set(f"{state} ({dbfs:.0f} dBFS)")
        elif kind == "update_found":
            if data is None:
                self.status.set(f"최신 버전입니다. (v{updater.current_version()})")
            elif messagebox.askyesno("LiveTranslator 업데이트",
                f"새 버전 v{data['version']}을 설치할까요?\n"
                "모델, 설정, 번역 기록은 그대로 유지됩니다."):
                self.apply_update(data)
            else:
                self.status.set("업데이트 취소됨")
        elif kind == "update_ready":
            self.status.set(f"v{data} 업데이트 준비 완료")
            if messagebox.askyesno("업데이트 완료",
                f"코드 업데이트 v{data} 다운로드를 완료했습니다.\n지금 재시작할까요?"):
                self.restart_app()
        elif kind == "error":
            if self.running:
                self.session_failure = str(data)[:180]
            self._model_loading_started = None
            self._model_loading_name = None
            self.status.set(f"오류: {data}")
        elif kind == "partial_loss":
            # Skipped audio leaves a gap, but the rest of the meeting is intact.
            self.session_notice = str(data)
        elif kind == "job_error":
            self.status.set(f"오류: {data}")
        elif kind == "speaker_review":
            self.conversation.reconcile(*data)
        elif kind == "voice_info":
            self.conversation.engine.set(data)
        elif kind == "voice_done":
            self._voice_busy = False
            self.conversation.engine.set(data[1])
            if data[0]:
                self.conversation.ai.set(True)
            self.status.set(data[1])
        elif kind == "line_done":
            self._translation_compare_busy = False
            win,field,msg,result,error = data
            if win.winfo_exists():
                if error:
                    msg.set(error)
                else:
                    warning,sep,target = result.partition(" · ")
                    bad = sep and warning.startswith("⚠")
                    field.delete("1.0","end")
                    field.insert("1.0",target if bad else result)
                    msg.set(warning if bad else "재번역 완료 · 저장을 눌러 적용하세요.")
        elif kind == "stage":
            phase,value = data
            if phase == "partial" and self.conversation.draft_ko:
                self._show_translation_preview("")
            self.conversation.stage(phase,value)
            if phase == "progress" and value[0] in self.conversation.queued:
                self.overlay_text.config(text="[임시] "+value[1])
            if value and phase in ("partial","queued"):
                self.overlay_text.config(text="[인식 중] "+str(value))
        elif kind == "refined":
            self.final_update(*data)
            self.status.set(data[0]+" · 최종 번역에서 확인")
        elif kind == "refine_done":
            self.final_update(data)
            self.status.set(data)
            self.summary_running = False
            self._start_ai_summary()
        elif kind == "original":
            self.last_original_at = time.monotonic()
            self.original.insert("end", data + "\n")
            self.original.see("end")
            if hasattr(self, "conversation"):
                self.conversation.pending.configure(text="번역 중 · " + data[:85])
        elif kind == "preview":
            self._show_translation_preview(data)
        elif kind == "result":
            original, translated = data
            self._show_translation_preview("")
            overlay = translated
            if hasattr(self, "conversation"):
                label, caption = self.conversation.append(original, translated)
                overlay = label + "  " + caption
                original = "[" + label + "] " + original
            self._last_confirmed_overlay = overlay
            self.translated.insert("end", translated + "\n")
            self.translated.see("end")
            self.overlay_text.config(text=overlay)
            self.save_transcript(original, translated)
        elif kind == "summary_status":
            self.status.set(data)
        elif kind == "summary_complete":
            self.summary_running = False
            self.status.set(f"AI 요약 TXT 저장 완료 · {data}")
        elif kind == "summary_error":
            self.summary_running = False
            self.status.set(f"AI 요약 TXT 생성 실패 · {data[:140]}")
        elif kind == "ended":
            problem = self.end_problem(data)
            if hasattr(self,"conversation"):
                chat = self.conversation
                for turn in list(chat.queued.values()):
                    chat.append(turn,"⚠ 번역 미처리 · "+str(turn))
                chat.clear_drafts()
                chat.pending.configure(text=problem or self.session_notice or "실시간 번역 처리 종료")
            self._show_translation_preview("")
            if data and self.session_record_path is not None:
                try:
                    with self.session_record_path.open("a", encoding="utf-8") as handle:
                        handle.write(f"\n[처리 진단]\n{data}\n")
                except OSError as exc:
                    self.status.set(f"오류: 처리 진단 저장 실패 · {exc}")
            self._model_loading_started = None
            self._model_loading_name = None
            if problem:
                self.final_update(problem)
                self.status.set(problem)
            elif not self.start_refinement():
                self._start_ai_summary()
            self.running = False
            self.set_live_indicator("idle")
            self.capture_started_at = None
            self.start_btn.config(state="normal")
            if hasattr(self, "profile_combo"):
                self.profile_combo.config(state="readonly")
            self.stop_btn.config(state="disabled")
            if not problem and not self.summary_running and self.stop_signal.is_set() and not self.status.get().startswith(("오류:", "오디오 캡처 오류:")):
                self.status.set(f"중지 완료 · {data}" if data else "중지 완료")

    def show_waiting_state(self):
        if (self.running and self.capture_started_at is not None
                and (self.last_audio_meter_at is None
                     or time.monotonic() - self.last_audio_meter_at > 5)
                and time.monotonic() - self.capture_started_at > 5):
            self.audio_state.set("오디오 데이터 수신 없음 · 다른 출력 장치 선택 또는 드라이버 확인")
            self.audio_meter.set(0)
        # Display elapsed time during the blocking first-run model download.
        # This does not interrupt the worker and never claims a download percent.
        started = getattr(self, "_model_loading_started", None)
        if started is not None and self.running:
            seconds_waiting = int(time.monotonic() - started)
            if seconds_waiting >= 8:
                model = self._model_loading_name or self._effective_asr_model(self.model.get())
                detail = (
                    "최초 다운로드 또는 캐시 확인 중일 수 있습니다"
                    if seconds_waiting < 90 else
                    "인터넷 연결·방화벽·Hugging Face 다운로드 상태를 확인하세요"
                )
                self.status.set(
                    f"Whisper {model} 준비 중 · {seconds_waiting}초 경과 · {detail}"
                )

    def close(self):
        """Exit from the dedicated button or title-bar X; stop capture first."""
        if getattr(self, "_translation_compare_busy", False):
            messagebox.showinfo("번역 비교", "비교 작업을 마친 뒤 종료해 주세요.")
            return
        if self.summary_running and not messagebox.askyesno(
            "최종 번역 또는 요약 생성 중",
            "최종 번역 또는 AI 요약을 작성 중입니다. 지금 종료하면 요약 TXT가 미완성일 수 있습니다. 종료할까요?",
        ):
            return
        if self._hym_install_busy and not messagebox.askyesno(
            "Hy-MT2 설치 중", "모델 다운로드를 중단하고 프로그램을 종료할까요?"
        ):
            return
        if self.running and not messagebox.askyesno(
            "LiveTranslator 종료",
            "번역이 진행 중입니다. 번역을 중지하고 프로그램을 종료할까요?",
        ):
            return
        if self.running:
            self.stop_signal.set()
        if hasattr(self,"final_cancel"):
            self.final_cancel.set()
        self._hym_install_cancel.set()
        try:
            self.persist()
        except (OSError, ValueError):
            pass
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
