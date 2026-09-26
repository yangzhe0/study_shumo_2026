"""Read-only auxiliary multilingual ASR and independent VAD of the 100 official clips.

No official text is passed to any model. The WAV and raw video are hashed and
the WAV PCM is compared with fresh FFmpeg decoding following the edit list.
Every accepted timestamp uses the original WAV origin. A VAD retry uses the
library's source-time restoration. Rejected attempts remain audit evidence,
never usable text/word anchors. Predictions are NOT human reference labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from platform_tools import media_tool, model_dir
import platform
import re
import subprocess
import sys
import time
import traceback
import wave

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OLD = ROOT
MODEL_DIR = model_dir("asr")
MODEL_REPO = "Systran/faster-whisper-base"
MODEL_REVISION = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
SCHEMA = "q1-asr-audit-v2.2"
ASR_CONFIG = json.loads((ROOT/'config/asr.json').read_text('utf-8'))
VAD_PARAMETERS = ASR_CONFIG['vad']
ASR_PARAMETERS = ASR_CONFIG['primary']
RETRY_PARAMETERS = ASR_CONFIG['retry']
QUALITY_GUARD = ASR_CONFIG['guard']


def repetition_loop(text):
    tokens = re.findall(r"\w+(?:['’]\w+)*", text.casefold())
    repeats = QUALITY_GUARD["consecutive_phrase_repetitions"]
    for size in range(QUALITY_GUARD["phrase_min_words"], QUALITY_GUARD["phrase_max_words"] + 1):
        for start in range(len(tokens) - size * repeats + 1):
            phrase = tokens[start:start + size]
            if all(tokens[start + i*size:start + (i+1)*size] == phrase for i in range(1, repeats)):
                return {"phrase": " ".join(phrase), "at_least_repetitions": repeats}
    return None


def assess_attempt(segments, duration, speech_duration):
    text = "".join(s["text"] for s in segments).strip()
    words = [w for s in segments for w in s["words"]]
    invalid = sum(not (np.isfinite(w["start"]) and np.isfinite(w["end"])
                       and 0 <= w["start"] < w["end"] <= duration + .04) for w in words)
    reasons = []
    if not text and speech_duration >= QUALITY_GUARD["min_speech_sec_for_nonempty_text"]:
        reasons.append("empty_transcript_despite_vad_speech")
    if text and speech_duration == 0:
        reasons.append("text_without_vad_speech")
    if text and not words:
        reasons.append("text_without_word_timestamps")
    if any(not np.isfinite(s["compression_ratio"]) or s["compression_ratio"] > QUALITY_GUARD["max_compression_ratio"] for s in segments):
        reasons.append("excessive_compression_ratio")
    if any(not np.isfinite(s["avg_logprob"]) or s["avg_logprob"] < QUALITY_GUARD["min_segment_logprob"] for s in segments):
        reasons.append("low_segment_log_probability")
    loop = repetition_loop(text)
    if loop:
        reasons.append("consecutive_phrase_repetition")
    if invalid > max(QUALITY_GUARD["invalid_word_tolerance"], QUALITY_GUARD["max_invalid_word_fraction"] * len(words)):
        reasons.append("excessive_invalid_word_timestamps")
    return {"accepted": not reasons, "reasons": reasons, "repetition": loop,
            "word_count": len(words), "invalid_word_timestamps": invalid,
            "max_compression_ratio": max((s["compression_ratio"] for s in segments), default=0.0)}


def decode_checked(model, audio, speech_duration):
    """Reject failed fallback results explicitly; never silently deduplicate text."""
    attempts = []
    for name, parameters in (("temperature_fallback", ASR_PARAMETERS), ("vad_repetition_retry", RETRY_PARAMETERS)):
        attempt = {"name": name, "parameters": deepcopy(parameters)}
        try:
            generated, info = model.transcribe(audio, **parameters)
            segments = [{"id": s.id, "start": float(s.start), "end": float(s.end), "text": s.text,
                         "avg_logprob": float(s.avg_logprob), "no_speech_prob": float(s.no_speech_prob),
                         "compression_ratio": float(s.compression_ratio), "temperature": float(s.temperature),
                         "words": [{"word": w.word, "start": float(w.start), "end": float(w.end),
                                    "probability": float(w.probability)} for w in s.words or []]} for s in generated]
            attempt.update(segments=segments, asr_text="".join(s["text"] for s in segments).strip(),
                           quality=assess_attempt(segments, len(audio)/16000, speech_duration),
                           language=info.language, language_probability=float(info.language_probability),
                           all_language_probs={k: float(v) for k, v in info.all_language_probs or []},
                           effective_options=asdict(info.transcription_options))
        except Exception as exc:
            attempt.update(segments=[], asr_text="", error=str(exc),
                           quality={"accepted": False, "reasons": ["decode_error"]})
        attempts.append(attempt)
        if attempt["quality"]["accepted"]:
            return attempt, attempts
    return None, attempts


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def rel(path: Path) -> str:
    return Path(os.path.relpath(path, ROOT)).as_posix()


def prepare_model(download: bool) -> dict:
    needed = ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]
    if download or any(not (MODEL_DIR / name).exists() for name in needed):
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir=str(MODEL_DIR),
                          allow_patterns=needed + ["README.md"])
    from faster_whisper.utils import get_assets_path
    assets = Path(get_assets_path())
    vad_models = list(assets.glob("*.onnx"))
    provenance = {
        "repo": MODEL_REPO, "revision": MODEL_REVISION,
        "download_source": f"https://huggingface.co/{MODEL_REPO}/tree/{MODEL_REVISION}",
        "model_files_sha256": {name: sha256(MODEL_DIR / name) for name in needed},
        "vad_files_sha256": {p.name: sha256(p) for p in vad_models},
        "vad_implementation": "faster-whisper 1.1.1 packaged Silero VAD ONNX",
    }
    write_json(MODEL_DIR / "provenance.json", provenance)
    return provenance


def inventory(native_dir=None) -> list[tuple[Path, dict]]:
    records = []
    for p in sorted((native_dir or ROOT / "native").glob("*/metadata.json")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        if "source" in meta and "sample_id" in meta["source"]:
            records.append((p.parent, meta["source"]))
    ids = [s["sample_id"] for _, s in records]
    if len(ids) != 100 or len(set(ids)) != 100:
        raise RuntimeError(f"Expected 100 unique samples; got {len(ids)}/{len(set(ids))}")
    return records


def read_verified_audio(folder: Path, source: dict) -> tuple[np.ndarray, dict]:
    audio_path = folder / "audio_16k.wav"
    video_path = ROOT / source["video_path"]
    video_hash = sha256(video_path)
    if video_hash != source["sha256"]:
        raise RuntimeError("Original video SHA256 differs from V1 metadata")
    with wave.open(str(audio_path), "rb") as wav:
        rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        pcm = wav.readframes(wav.getnframes())
    if (rate, channels, width) != (16000, 1, 2):
        raise RuntimeError(f"Expected mono16k PCM16; got {(rate, channels, width)}")
    cmd = [str(media_tool('ffmpeg')), "-v", "error", "-i", str(video_path),
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"]
    decoded = subprocess.run(cmd, check=True, capture_output=True).stdout
    if pcm != decoded:
        raise RuntimeError("Existing WAV PCM differs from fresh default edit-list decoding")
    offset = float(source.get("audio_start_sec", 0)) - float(source.get("video_start_sec", 0))
    if abs(offset) > 1e-6:
        raise RuntimeError("Non-zero stream start difference requires explicit timestamp offset mapping")
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    absolute = np.abs(x)
    stats = {
        "duration_sec": len(x) / rate, "sample_rate": rate, "channels": channels,
        "sample_count": len(x), "rms": float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0,
        "peak": float(absolute.max()) if len(x) else 0.0,
        "clipped_fraction": float(np.mean(absolute >= 32767 / 32768)) if len(x) else 0.0,
        "exact_zero_fraction": float(np.mean(x == 0)) if len(x) else 1.0,
    }
    return x, {
        "source_path": source["video_path"], "source_sha256": video_hash,
        "audio_path": rel(audio_path), "audio_sha256": sha256(audio_path),
        "audio_pcm_sha256": hashlib.sha256(pcm).hexdigest(), "audio_stats": stats,
        "waveform_verified_against_original_default_ffmpeg": True,
        "time_basis": "seconds relative to official edit-list presentation start; no VAD concatenation",
        "audio_to_video_time_offset_sec": offset,
    }


def language_windows(model, x: np.ndarray, vad: list[dict]) -> list[dict]:
    """Local language evidence, uncalibrated; short windows must remain uncertain."""
    windows = []
    n = len(x)
    for start in range(0, n, 6 * 16000):
        end = min(n, start + 6 * 16000)
        voiced = sum(max(0, min(end, v["end_sample"]) - max(start, v["start_sample"])) for v in vad)
        if voiced < 16000 or end - start < 16000:
            continue
        lang, prob, all_probs = model.detect_language(audio=x[start:end])
        windows.append({"start": start / 16000, "end": end / 16000,
                        "vad_speech_duration": voiced / 16000,
                        "language": lang, "probability": float(prob),
                        "all_language_probs": {k: float(v) for k, v in all_probs}})
    return windows


def process(model, folder: Path, source: dict) -> dict:
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    t0 = time.perf_counter()
    x, record = read_verified_audio(folder, source)
    record.update(sample_id=source["sample_id"], key=folder.name, status="completed")
    spans = get_speech_timestamps(x, VadOptions(**VAD_PARAMETERS), sampling_rate=16000)
    vad = [{"start_sample": int(s["start"]), "end_sample": int(s["end"]),
            "start": int(s["start"]) / 16000, "end": int(s["end"]) / 16000} for s in spans]
    record["vad_intervals"] = vad
    record["speech_duration"] = sum(v["end"] - v["start"] for v in vad)
    record["speech_ratio"] = record["speech_duration"] / max(len(x) / 16000, 1e-9)
    if record["audio_stats"]["peak"] == 0 or len(x) == 0:
        record.update(asr_text="", language=None, language_probability=None,
                      all_language_probs={}, segments=[], words=[], language_windows=[],
                      asr_skipped_reason="exact_zero_audio")
    else:
        accepted, attempts = decode_checked(model, x, record["speech_duration"])
        record["decoding_attempts"] = attempts
        record["quality_guard"] = deepcopy(QUALITY_GUARD)
        if accepted is None:
            record.update(status="rejected_quality", asr_text="", segments=[], words=[],
                          language=None, language_probability=None, all_language_probs={},
                          language_windows=[], asr_rejection_reasons=attempts[-1]["quality"]["reasons"],
                          accepted_attempt=None)
        else:
            segments = accepted["segments"]
            words = [dict(w, segment_id=s["id"], segment_avg_logprob=s["avg_logprob"],
                          segment_no_speech_prob=s["no_speech_prob"]) for s in segments for w in s["words"]]
            for word in words:
                word["time_in_audio_bounds"] = (0 <= word["start"] < word["end"] <= len(x) / 16000 + .04)
            record.update(asr_text=accepted["asr_text"], language=accepted["language"],
                          language_probability=accepted["language_probability"],
                          all_language_probs=accepted["all_language_probs"], segments=segments, words=words,
                          language_windows=language_windows(model, x, vad), accepted_attempt=accepted["name"])
    record["warnings"] = (["ASR_rejected_after_quality_retries"] if record["status"] == "rejected_quality" else [])
    if record["speech_duration"] < 1:
        record["warnings"].append("insufficient_speech_for_reliable_language_identification")
    if record["asr_text"] and not vad:
        record["warnings"].append("ASR_text_without_VAD_speech_possible_hallucination")
    if any(not w["time_in_audio_bounds"] for w in record["words"]):
        record["warnings"].append("ASR_word_timestamp_outside_audio_or_zero_duration")
    record["confidence_interpretation"] = "Raw model scores; uncalibrated, not ground-truth correctness probabilities"
    record["elapsed_sec"] = round(time.perf_counter() - t0, 4)
    record["completed_at"] = utc_now()
    record["decoding_policy"] = dict(schema_version=SCHEMA, primary=deepcopy(ASR_PARAMETERS),
                                      retry=deepcopy(RETRY_PARAMETERS), guard=deepcopy(QUALITY_GUARD),
                                      code_sha256=sha256(Path(__file__)))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "recomputed_evidence/asr_audit.json")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--sample-id", action="append", help="Rerun official sample ID(s), preserving all other audit records")
    parser.add_argument("--base-audit", type=Path, help="Existing full audit for a selected rerun")
    parser.add_argument("--native-dir", type=Path, default=ROOT / "native")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    from faster_whisper import WhisperModel
    provenance = prepare_model(args.download_model)
    model = WhisperModel(str(MODEL_DIR), device="cpu", compute_type="int8",
                         cpu_threads=args.threads, num_workers=1, local_files_only=True)
    records = inventory(args.native_dir.resolve())
    parameters = {"asr": ASR_PARAMETERS, "retry_asr": RETRY_PARAMETERS, "quality_guard": QUALITY_GUARD, "vad": VAD_PARAMETERS,
                  "device": "cpu", "compute_type": "int8", "cpu_threads": args.threads,
                  "language_local_window_sec": 6, "language_local_min_speech_sec": 1}
    if args.sample_id:
        if args.limit != 100:
            parser.error("--sample-id cannot be combined with --limit")
        baseline = args.base_audit or args.output
        result = json.loads(baseline.read_text(encoding="utf-8-sig"))
        by_key = {r["key"]: r for r in result["samples"]}
        selected = set(args.sample_id)
        available = {source["sample_id"] for _, source in records}
        if len(by_key) != 100 or set(by_key) != {folder.name for folder, _ in records} or not selected.issubset(available):
            raise RuntimeError("Selected official sample IDs or baseline inventory mismatch")
        if result.get("model") != provenance:
            raise RuntimeError("Baseline model provenance differs; use a separate full run")
        replaced = {}
        for folder, source in records:
            if source["sample_id"] not in selected:
                continue
            record = process(model, folder, source)
            record["runtime"] = {"parameters": parameters, "python": sys.version,
                                 "faster_whisper": importlib.metadata.version("faster-whisper")}
            record["previous_record_sha256"] = hashlib.sha256(json.dumps(by_key[folder.name], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            replaced[source["sample_id"]] = record
            print(json.dumps({"sample_id": source["sample_id"], "status": record["status"], "asr_text": record["asr_text"],
                              "accepted_attempt": record.get("accepted_attempt"),
                              "attempts": [{"name": x["name"], **x["quality"]} for x in record.get("decoding_attempts", [])]}, ensure_ascii=False), flush=True)
        result["samples"] = [replaced.get(r["sample_id"], r) for r in result["samples"]]
        result["schema_version"] = SCHEMA
        result["parameter_scope"] = "Top-level parameters describe original batch; decoding_policy/runtime on rerun records override them. Other records were not rerun."
        result.setdefault("targeted_reruns", []).append({"sample_ids": sorted(selected), "completed_at": utc_now(),
                                                       "baseline_sha256": sha256(baseline), "parameters": parameters,
                                                       "code_sha256": sha256(Path(__file__))})
        result["updated_at"] = utc_now()
        result["summary"] = dict(Counter(r["status"] for r in result["samples"]))
        # Complete processing before writing; preserve original output bytes first.
        if args.output.exists():
            backup = args.output.parent / "asr_history" / (utc_now().replace(":", "-") + ".json")
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(args.output.read_bytes())
        write_json(args.output, result)
        if any(r["status"] != "completed" for r in replaced.values()):
            raise SystemExit("ASR rejected: attempts retained, usable text and word anchors withheld")
        return
    previous = {}
    if args.output.exists() and not args.force:
        prev = json.loads(args.output.read_text(encoding="utf-8"))
        if (prev.get("schema_version") == SCHEMA and prev.get("model") == provenance
                and prev.get("parameters") == parameters):
            previous = {r["sample_id"]: r for r in prev["samples"]}
    packages = ["faster-whisper", "ctranslate2", "onnxruntime", "av", "numpy", "torch", "transformers", "huggingface-hub"]
    result = {
        "schema_version": SCHEMA, "created_at": utc_now(), "model": provenance,
        "software": {p: importlib.metadata.version(p) for p in packages},
        "python": sys.version, "platform": platform.platform(),
        "parameters": parameters,
        "official_data_policy": "Original videos/text/labels untouched. ASR is auxiliary evidence only; no official-text prompt.",
        "samples": [],
    }
    for index, (folder, source) in enumerate(records):
        if index >= args.limit:
            result["samples"].append({"sample_id": source["sample_id"], "key": folder.name, "status": "pending"})
            continue
        old = previous.get(source["sample_id"])
        if (old and old.get("status") == "completed" and old.get("audio_sha256") == sha256(folder / "audio_16k.wav")
                and old.get("source_sha256") == sha256(ROOT / source["video_path"])):
            record = old
            print(f"[{index + 1}/100] reused {source['sample_id']}", flush=True)
        else:
            try:
                record = process(model, folder, source)
                print(f"[{index + 1}/100] {source['sample_id']} lang={record['language']} speech={record['speech_duration']:.2f}s {record['asr_text'][:70]}", flush=True)
            except Exception as exc:
                record = {"sample_id": source["sample_id"], "key": folder.name,
                          "status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
                print(f"[{index + 1}/100] FAILED {source['sample_id']}: {exc}", flush=True)
        result["samples"].append(record)
        result["updated_at"] = utc_now()
        result["summary"] = dict(Counter(r["status"] for r in result["samples"]))
        write_json(args.output, result)
    result["updated_at"] = utc_now()
    result["summary"] = dict(Counter(r["status"] for r in result["samples"]))
    write_json(args.output, result)
    print(json.dumps(result["summary"]), flush=True)
    if any(r["status"] in {"failed", "rejected_quality"} for r in result["samples"]):
        raise SystemExit("ASR run contains failed/rejected samples; see output records")


if __name__ == "__main__":
    main()
