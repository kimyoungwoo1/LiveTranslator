"""Public human-speech ASR replay; report measured results, never hide failures.

Uses the public LibriSpeech dummy subset, not customer/user recordings.
Requires faster-whisper, scipy, pyarrow, huggingface_hub, numpy.
This is read speech on runner hardware, not simultaneous meeting translation.
"""
import io
import json
from pathlib import Path
import sys
from types import ModuleType
import time
from unittest import mock

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Only Windows device APIs are unused in file replay.
with mock.patch.dict(sys.modules, {"pyaudiowpatch": ModuleType("pyaudiowpatch")}):
    from streaming_pipeline import replay_recognition, decode_local_audio, SpeakerEncoder

DATASET = "hf-internal-testing/librispeech_asr_dummy"

def main():
    file = hf_hub_download(DATASET, "clean/validation-00000-of-00001.parquet",
                           repo_type="dataset")
    table = pq.read_table(file, columns=["audio","text","id"])
    parts, references, ids = [], [], []
    for row in table.slice(0, 5).to_pylist():
        audio = decode_local_audio(io.BytesIO(row["audio"]["bytes"]), max_seconds=60)
        parts.extend([audio, np.zeros(3200, dtype=np.float32)])
        references.append(row["text"])
        ids.append(row["id"])
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        encoder = SpeakerEncoder(folder, print)
        embeddings = [encoder(x) for x in parts[::2]]
        if not all(x is not None and len(x) >= 64 and np.isfinite(x).all() for x in embeddings):
            raise RuntimeError("Invalid speech embedding")
        similarity = float(embeddings[0] @ encoder(parts[0]*.8))
        print("Speaker model: 5 real utterances, dimension", len(embeddings[0]), "gain consistency", similarity)
        if similarity < .85:
            raise RuntimeError("Unstable embedding")
    signal = np.concatenate(parts)
    reference = " ".join(references)
    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
    report = {"dataset": DATASET, "ids": ids, "model": "small",
              "reference": reference, "audio_seconds": len(signal)/16000,
              "note": "Real read-speech ASR only; no microphone or concurrent translation. No automatic winner.",
              "results": []}
    for timed in (False, True):
        result = replay_recognition(signal, model, 5, timed=timed, reference=reference,
                                    progress=lambda message: print(message, flush=True))
        report["results"].append(result)
        print(json.dumps({k:v for k,v in result.items()
                          if k not in ("recognized","translation_inputs")}, ensure_ascii=False), flush=True)
    output = ROOT / "benchmarks" / "results" / "public_asr_current.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    import os
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as handle:
            handle.write("## Public speech ASR replay\n\n")
            handle.write("|Path|WER|Compute RTF|Audio seconds|\n|---|---:|---:|---:|\n")
            for row in report["results"]:
                handle.write(f"|{row['path']}|{row['wer']['wer']:.2%}|{row['compute_rtf']}|{row['audio_seconds']}|\n")
            handle.write("\nReal read speech, not meeting audio. Translation and live latency are not measured here.\n")

    # v0.7.0 on this same five-recording sample scored 11.92% timed WER.
    # Allow 3 absolute points of variation, and compare both paths on this host.
    legacy, timed = (row["wer"]["wer"] for row in report["results"])
    if timed > .1492 or timed > legacy + .03:
        raise SystemExit(f"ASR regression: timed {timed:.2%}, legacy {legacy:.2%}")


if __name__ == "__main__":
    main()
