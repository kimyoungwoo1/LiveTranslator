#!/usr/bin/env python3
"""Compare ways of asking a local model for the same dialogue (CPU, llama-server).

Never changes the app or its models. Used only by the context-experiment workflow.
"""
import argparse, json, re, statistics, subprocess, sys, time
from pathlib import Path
from types import ModuleType
from urllib import request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.modules.setdefault("pyaudiowpatch", ModuleType("pyaudiowpatch"))
import streaming_pipeline as app

# Speaker, sentence. "supplier" is the reported call; the others are unrelated
# conversations, so that a setting that only suits one call is noticed.
DIALOGUES = {
    "supplier": [
        ("A", "Hello, Junko Mori speaking."),
        ("B", "Hi Junko. It's Andrea here from Red Band. How are you?"),
        ("A", "I'm fine, thanks. And you?"),
        ("B", "Very well, thanks. I'm just calling about the order we placed last week."),
        ("A", "Is there a problem with it?"),
        ("B", "No, no. The delivery arrived this morning. It's about the invoice."),
        ("B", "This is a little... uh... difficult. But I need to ask you for an extension on the payment terms."),
        ("B", "I know there are usually 30 days but we're having some cash flow problems."),
        ("B", "Could you give us 60 days for this one?"),
        ("A", "Let me see what I can do. I'll need to talk to my manager."),
        ("A", "Yes, that should be fine. Could you send me an email to confirm it?"),
        ("B", "Of course. I'll do it right away. Actually, I'd also like to place another order."),
        ("B", "That's great, Junko. I appreciate your help."),
        ("A", "And we appreciate your business, Andrea. It works both ways."),
        ("B", "I'll be in touch soon. Goodbye."),
    ],
    "incident": [
        ("A", "Morning. Did you get a chance to look at the login issue?"),
        ("B", "I did. It only happens when the session has expired."),
        ("A", "So it's not the update we pushed on Friday?"),
        ("B", "No, that one's fine. It was there before, we just never noticed."),
        ("A", "Okay. How long do you think it'll take to fix?"),
        ("B", "Two days, maybe three if the tests give us trouble."),
        ("A", "That's cutting it close. The client is expecting it by Thursday."),
        ("B", "I could ship a workaround first and do it properly next week."),
        ("A", "Let's do that. Can you walk them through it on the call?"),
        ("B", "Sure, but I'd rather you handled the pricing questions."),
        ("A", "Fair enough. I'll take those."),
    ],
    "clinic": [
        ("A", "Good afternoon, how can I help you?"),
        ("B", "Hi, I've got an appointment at three, but I'm running late."),
        ("A", "No problem. Can I take your name?"),
        ("B", "It's Laura Bennett. That's Bennett with two t's."),
        ("A", "Thank you. The doctor can still see you if you get here by half past."),
        ("B", "I don't think I'll make it. Is there anything later?"),
        ("A", "We had a cancellation at five. Would that work?"),
        ("B", "That would be perfect. Do I need to bring anything?"),
        ("A", "Just your insurance card. And please don't eat anything for two hours before."),
        ("B", "Got it. Thanks for fitting me in."),
    ],
}
DIALOGUES["interview"] = [
    ("A", "Thanks for coming in today. Did you find the place all right?"),
    ("B", "Yes, no trouble at all. The directions were really clear."),
    ("A", "Great. So, tell me a bit about what you're doing now."),
    ("B", "I'm running a small support team. There are six of us, and we cover the whole of Asia."),
    ("A", "And what made you want to leave?"),
    ("B", "It's not that I'm unhappy there. I just feel I've gone as far as I can."),
    ("A", "That makes sense. How would you feel about traveling?"),
    ("B", "I don't mind it, as long as it's not every week."),
    ("A", "It's usually once a month, sometimes twice when we open a new site."),
    ("B", "That's fine with me. When would you want me to start?"),
    ("A", "Ideally in March, but we can be flexible."),
    ("A", "We'll get back to you by the end of next week either way."),
]
# Pieces the way the recognizer really delivers them: cut at pauses, few commas.
DIALOGUES["fragments"] = [
    ("A", "so the shipment from Busan"),
    ("A", "is going to be about four days late."),
    ("B", "Four days? What happened?"),
    ("A", "There was a problem with the customs papers but it's been sorted out."),
    ("B", "Okay let me check with the warehouse and"),
    ("B", "I'll call you back this afternoon."),
    ("A", "I'm really sorry about this."),
    ("B", "Don't worry about it. These things happen."),
    ("B", "Just let me know if anything changes."),
    ("A", "Will do. Thanks for being so understanding."),
]
SCENE = "A live conversation between two adults who are polite to each other. Speaker A and Speaker B take turns."
STYLE = "natural spoken Korean, polite 존댓말"


def minimal(text):
    return ("Translate the following text into Korean. Note that you should only output the translated "
            "result without any additional explanation:\n\n" + text)


def with_context(history, speaker, text, korean):
    lines = []
    for who, source, target in history[-5:]:
        lines.append(f"{who}: {source}" + (f"\n   → {target}" if korean else ""))
    background = SCENE + "\n" + ("\n".join(lines) if lines else "(start of the conversation)")
    background += f"\nThe next line is spoken by {speaker}. Style: {STYLE}."
    return (f"[Background Information]\n{background}\n\nPlease translate the following text into Korean, "
            "taking the provided background information into consideration. Output only the translation "
            f"of the source text.\n\n[Source Text]\n{text}")


SHORT_STYLE = "polite spoken Korean (존댓말, -습니다/-세요), natural, no 당신"


def style_only(text):
    """The model card's own style template, nothing else."""
    return ("Please translate the following text into Korean. Note that the translation style must strictly "
            f"conform to [{SHORT_STYLE}]:\n\n{text}")


def style_context(history, speaker, text):
    """The model card's background template with only the last three turns."""
    lines = [f"{who}: {source}" for who, source, _ in history[-3:]]
    if not lines:
        return style_only(text)
    return ("[Background Information]\n" + "\n".join(lines) + f"\n(next speaker: {speaker})\n\n"
            "Please translate the following text into Korean, taking the provided background information into "
            f"consideration. Note that the translation style must strictly conform to [{SHORT_STYLE}].\n\n"
            f"[Source Text]\n{text}")


def whole(turns):
    body = "\n".join(f"{i}. {who}: {text}" for i, (who, text) in enumerate(turns, 1))
    return (f"[Background Information]\n{SCENE} Style: {STYLE}.\n\nPlease translate the following text into Korean, "
            "taking the provided background information into consideration. Keep every line, its number and its "
            f"speaker letter. Output only the translation.\n\n[Source Text]\n{body}")


def find_model(name):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    fixed = {"hymt2-1.8b": "tencent/Hy-MT2-1.8B-GGUF", "hymt3-1.8b": "tencent/Hy-MT3-1.8B-GGUF",
             "hymt3-7b": "tencent/Hy-MT3-7B-GGUF"}
    repos = [fixed[name]] if name in fixed else [
        m.id for author in ("google", "ggml-org", "unsloth")
        for m in api.list_models(author=author, search="gemma-4-E4B", limit=40) if "gguf" in m.id.lower()]
    print("candidates", repos, flush=True)
    for pattern in (r"Q4_K_M\.gguf$", r"q4_0[^/]*\.gguf$", r"q4[^/]*\.gguf$"):
        for repo in sorted(repos, key=lambda r: "qat" not in r.lower()):
            if name not in fixed and "-it" not in repo.lower():
                continue
            for item in api.model_info(repo, files_metadata=True).siblings:
                if re.search(pattern, item.rfilename, re.I) and "mmproj" not in item.rfilename.lower() \
                        and "mtp" not in item.rfilename.lower():
                    print("MODEL", repo, item.rfilename, item.size, flush=True)
                    return repo, item.rfilename, item.size, hf_hub_download(repo, item.rfilename)
    raise SystemExit("no model file found")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--server", required=True)
    args = parser.parse_args()
    repo, filename, size, path = find_model(args.model)
    port = 18090
    log = open("/tmp/server.log", "w")
    server = subprocess.Popen([args.server, "--model", path, "--host", "127.0.0.1", "--port", str(port),
                               "--threads", "4", "--ctx-size", "4096", "--n-gpu-layers", "0", "--parallel", "1"],
                              stdout=log, stderr=subprocess.STDOUT)

    def ask(prompt, limit=220):
        payload = {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                   "max_tokens": limit, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        req = request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(payload).encode(),
                              {"Content-Type": "application/json"})
        with request.urlopen(req, timeout=400) as response:
            return json.loads(response.read())["choices"][0]["message"]["content"].strip()

    out = {"model": repo, "file": filename, "bytes": size, "rows": []}
    try:
        for _ in range(240):
            if server.poll() is not None:
                raise SystemExit(Path("/tmp/server.log").read_text()[-3000:])
            try:
                with request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        break
            except OSError:
                pass
            time.sleep(1)
        ask(minimal("Hello."))
        import psutil
        backend = None
        if args.model.endswith("1.8b"):
            backend = app.HyMT2Backend("/tmp/none", model_version="Hy-MT2" if "mt2" in args.model else "Hy-MT3")
            backend.process, backend.port = server, port

        def record(variant, dialogue, speaker, text, call):
            begin = time.perf_counter()
            result = call()
            took = round(time.perf_counter() - begin, 2)
            out["rows"].append(dict(variant=variant, dialogue=dialogue, speaker=speaker,
                                    source=text, output=result, seconds=took))
            print(f"{variant:10}|{took:6.2f}s|{speaker}|{text}|{result!r}", flush=True)
            return result

        def chat(messages):
            payload = {"messages": messages, "temperature": 0, "max_tokens": 220, "stream": False}
            req = request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(payload).encode(),
                                  {"Content-Type": "application/json"})
            with request.urlopen(req, timeout=400) as response:
                return json.loads(response.read())["choices"][0]["message"]["content"].strip()

        zh_style = "自然流畅的韩语口语，全程使用礼貌的敬语（존댓말，-습니다/-세요），不使用“당신”和半语"

        def zh(text, past):
            background = "【背景信息】\n前面的对话：\n" + "\n".join("- " + p[0] for p in past[-3:]) + "\n\n" if past else ""
            joined = "请结合背景信息将以下文本翻译为韩语，不要翻译背景信息。" if past else "请将以下文本翻译为韩语。"
            return (background + joined + "只需要输出翻译后的结果，不要额外解释。\n"
                    f"注意翻译的风格要严格符合【{zh_style}】\n\n" + ("【待翻译文本】\n" if past else "") + text)

        def en(text):
            return ("Please translate the following text into Korean. Note that the translation style must strictly "
                    f"conform to [{SHORT_STYLE}]. Output only the translation:\n\n{text}")

        seed = [("Thanks for waiting. Shall we get started?", "기다려 주셔서 감사합니다. 시작할까요?"),
                ("I'm not sure about that. Could you check it for me?", "그건 잘 모르겠습니다. 확인해 주시겠어요?")]

        def turns_of(build, past, text):
            messages = []
            for source, target in (seed + past)[-4:]:
                messages += [{"role": "user", "content": build(source)}, {"role": "assistant", "content": target}]
            return messages + [{"role": "user", "content": build(text)}]

        kinds = {
            "zh_style": lambda text, past: chat([{"role": "user", "content": zh(text, [])}]),
            "zh_ctx": lambda text, past: chat([{"role": "user", "content": zh(text, past)}]),
            "chat_min": lambda text, past: chat(turns_of(minimal, past, text)),
            "chat_style": lambda text, past: chat(turns_of(en, past, text)),
            "chat_zh": lambda text, past: chat(turns_of(lambda s: zh(s, []), past, text)),
        }
        for name, turns in DIALOGUES.items():
            if name in ("interview", "fragments"):
                previous = ""
                for who, text in turns:
                    record("app", name, who, text, lambda: backend.translate_final(text, "en", previous_source=previous))
                    previous = app.context_tail(previous, text)
            for kind, call in kinds.items():
                past = []
                for who, text in turns:
                    past.append((text, record(kind, name, who, text, lambda: call(text, past))))
        out["server_memory_mb"] = round(psutil.Process(server.pid).memory_info().rss / 1048576)
        for variant in dict.fromkeys(r["variant"] for r in out["rows"]):
            times = [r["seconds"] for r in out["rows"] if r["variant"] == variant]
            print(f"SUMMARY {variant} median {statistics.median(times):.2f}s max {max(times):.2f}s")
        print("MEMORY_MB", out["server_memory_mb"], "FILE_MB", round(size / 1048576))
    finally:
        server.terminate()
        Path("context-result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
