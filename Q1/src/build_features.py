"""Quality-gated multimodal features on the official edit-list presentation axis.

Never edit sources/V1 and never use official labels to decide quality or alignment.
The only text encoder input is the unchanged official transcript (V1 frozen BERT).
"""
from pathlib import Path
import argparse
import collections
import csv
import hashlib
import json
import math
import os
import re
import sys
import zipfile

import numpy as np
from transformers import AutoTokenizer
from platform_tools import model_dir

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
V1 = ROOT
OUT = ROOT / "reproduced"
sys.path.insert(0, str(V1))
from ctc_transcript import NUMBER_READINGS


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def us(value):
    return np.rint(np.asarray(value) * 1000000).astype(np.int64)


def units(text):
    raw = text.strip().replace("’", "'").upper().strip('.,;:!?()[]"')
    raw = NUMBER_READINGS.get(raw, raw)
    return [re.sub("[^A-Z0-9]", "", w) for w in raw.split() if re.sub("[^A-Z0-9]", "", w)]


def ordered_matches(a, b):
    """Longest common subsequence with deterministic earliest-ASR tie breaking."""
    n, m = len(a), len(b)
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            score[i, j] = (1 + score[i + 1, j + 1] if a[i] == b[j]
                           else max(score[i + 1, j], score[i, j + 1]))
    result = []
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            result.append((i, j)); i += 1; j += 1
        elif score[i + 1, j] >= score[i, j + 1]:
            i += 1
        else:
            j += 1
    return result


def union(intervals):
    merged = []
    for start, end in sorted((float(a), float(b)) for a, b in intervals if b > a):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def overlap(start, end, intervals):
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in union(intervals))


def diagnostics(words, audit, config):
    official, official_owner = [], []
    recognized, recognized_owner = [], []
    for w in words:
        values = units(w["normalized"]) if w.get("normalized") else []
        official.extend(values); official_owner.extend([w["word_index"]] * len(values))
    for i, w in enumerate(audit.get("words", [])):
        values = units(w["word"])
        recognized.extend(values); recognized_owner.extend([i] * len(values))
    pairs = ordered_matches(official, recognized)
    ratio = len(pairs) / max(1, len(official))
    probs = [float(w.get("probability", 0)) for w in audit.get("words", [])]
    mean_prob = float(np.mean(probs)) if probs else 0.0
    segments = audit.get("segments", [])
    logs = [float(s["avg_logprob"]) for s in segments if s.get("avg_logprob") is not None]
    compressions = [float(s["compression_ratio"]) for s in segments if s.get("compression_ratio") is not None]
    avg_log = float(np.mean(logs)) if logs else -999.0
    max_compression = max(compressions, default=0.0)
    stats = audit.get("audio_stats", {})
    duration = float(stats.get("duration_sec", 0))
    vad = [(max(0, v["start"]), min(duration, v["end"])) for v in audit.get("vad_intervals", [])]
    speech = sum(b-a for a, b in union(vad))
    lang = audit.get("language")
    lang_p = float(audit.get("language_probability") or 0)
    q = config["quality"]
    recognizable = bool(recognized and mean_prob >= q["asr_mean_word_probability"]
                        and avg_log >= q["asr_avg_logprob_min"]
                        and max_compression <= q["asr_compression_ratio_max"])
    english = lang == "en" and lang_p >= q["english_candidate"]
    confident_nonenglish_windows = [w for w in audit.get("language_windows", [])
        if w.get("language") not in (None, "en") and w.get("probability", 0) >= q["language_confident"]
        and w.get("vad_speech_duration", 0) >= 0.5]
    invalid_asr_times = sum(not w.get("time_in_audio_bounds", True) for w in audit.get("words", []))
    flags, reasons = [], []
    if audit.get("status") not in ("ok", "completed", "success"):
        flags.append("Q6"); reasons.append("auxiliary_asr_failed_or_pending")
    elif float(stats.get("peak", 0)) == 0 or (speech < q["min_speech_sec"] and not recognizable):
        flags.append("Q3"); reasons.append("no_reliable_vad_speech_candidate")
    elif speech < q["min_speech_sec"]:
        flags.append("Q6"); reasons.append("vad_asr_disagreement")
    else:
        if (lang and lang != "en" and lang_p >= q["language_confident"]) or confident_nonenglish_windows:
            flags.append("Q4"); reasons.append("non_english_language_candidate")
        if (float(stats.get("clipped_fraction", 0)) > q["clip_fraction_max"]
                or (english and (mean_prob < q["asr_low_word_probability"]
                                  or avg_log < q["asr_avg_logprob_min"]
                                  or max_compression > q["asr_compression_ratio_max"]))
                or invalid_asr_times > max(2, 0.1 * len(audit.get("words", [])))):
            flags.append("Q5"); reasons.append("poor_audio_or_unreliable_recognition_candidate")
        if not flags and english and recognizable:
            if ratio < q["official_match_mismatch"]:
                flags.append("Q2"); reasons.append("low_official_asr_ordered_match")
            elif ratio >= q["official_match_normal"]:
                extra = len(recognized) - len(pairs)
                if extra >= q["min_extra_words"] and extra / max(1, len(recognized)) >= q["extra_word_fraction"]:
                    flags.append("Q1"); reasons.append("recognized_speech_not_covered_by_official_text")
                else:
                    flags.append("Q0"); reasons.append("automatically_consistent_candidate")
            else:
                flags.append("Q6"); reasons.append("intermediate_match_requires_review")
        elif not flags:
            flags.append("Q6"); reasons.append("language_or_recognition_uncertain")
    metrics = dict(official_match_ratio=ratio, official_normalized_units=len(official),
                   asr_normalized_units=len(recognized), ordered_matched_units=len(pairs),
                   extra_asr_units=len(recognized)-len(pairs), mean_asr_word_probability=mean_prob,
                   mean_segment_logprob=avg_log if logs else None,
                   max_compression_ratio=max_compression, language=lang,
                   language_probability=lang_p, vad_speech_sec=speech,
                   vad_speech_ratio=speech/duration if duration else 0,
                   audio_rms=stats.get("rms"), audio_peak=stats.get("peak"),
                   clipped_fraction=stats.get("clipped_fraction"))
    metrics.update(invalid_asr_word_timestamps=invalid_asr_times,
                   confident_nonenglish_windows=len(confident_nonenglish_windows))
    return flags, reasons, metrics, pairs, official_owner, recognized_owner, vad


def align_words(words, audit, flags, pairs, official_owner, recognized_owner, vad, duration, config):
    matching = dict(pairs)
    contiguous = {}
    for k, (a, b) in enumerate(pairs):
        left = k
        while left > 0 and pairs[left-1] == (pairs[left][0]-1, pairs[left][1]-1):
            left -= 1
        right = k
        while right+1 < len(pairs) and pairs[right+1] == (pairs[right][0]+1, pairs[right][1]+1):
            right += 1
        contiguous[a] = right-left+1
    result = []
    permitted = set(flags).issubset({"Q0", "Q1"})
    for original in words:
        i = original["word_index"]
        needed = [j for j, owner in enumerate(official_owner) if owner == i]
        matched = [j for j in needed if j in matching]
        indexes = sorted(set(recognized_owner[matching[j]] for j in matched))
        row = dict(word_index=i, word=original["word"], normalized=original["normalized"],
                   char_start=original["char_start"], char_end=original["char_end"],
                   start_sec=None, end_sec=None, alignment_valid=False, method="unassigned",
                   asr_word_indices=indexes, reasons=[],
                   lexical_match_complete=bool(needed and len(matched) == len(needed)),
                   legacy_ctc_start=original["start_sec"], legacy_ctc_end=original["end_sec"],
                   legacy_ctc_score=original.get("ctc_mean_score"))
        if not needed:
            row["reasons"].append("official_nonspoken_annotation_or_punctuation")
        elif not permitted:
            row["reasons"].append("sample_quality_gate:" + "+".join(flags))
        elif len(matched) != len(needed):
            row["reasons"].append("official_word_not_fully_matched")
        elif any(contiguous[j] < config["alignment"]["min_contiguous_matched_units"] for j in needed):
            row["reasons"].append("isolated_lexical_match")
        else:
            candidates = [audit["words"][j] for j in indexes]
            start = min(float(w["start"]) for w in candidates)
            end = max(float(w["end"]) for w in candidates)
            confidence = min(float(w.get("probability", 0)) for w in candidates)
            audio_end = min(duration, audit.get("audio_stats", {}).get("duration_sec", duration))
            if any(not w.get("time_in_audio_bounds", True) for w in candidates) or start < 0 or end > audio_end or us(end) <= us(start):
                row["reasons"].append("empty_or_out_of_range_interval")
            elif confidence < config["alignment"]["min_word_probability"]:
                row["reasons"].append("low_asr_word_probability")
            elif overlap(start, end, vad) / (end-start) < config["alignment"]["min_vad_overlap_fraction"]:
                row["reasons"].append("insufficient_vad_overlap")
            else:
                row.update(start_sec=start, end_sec=end, alignment_valid=True,
                           method="official_word_matched_to_auxiliary_asr_time",
                           auxiliary_word_probability=confidence)
                error = max(abs(start-original["start_sec"]), abs(end-original["end_sec"]))
                row["ctc_asr_max_boundary_disagreement_sec"] = error
                row["ctc_agrees_within_tolerance"] = error <= config["alignment"]["ctc_comparison_tolerance_sec"]
                # Agreement is diagnostic, not an independent manual accuracy measurement.
        result.append(row)
    return result


def grid(duration, step):
    stop = int(us(duration)); step = int(us(step))
    starts = np.arange(0, stop, step, dtype=np.int64)
    return np.stack([starts, np.minimum(starts+step, stop)], axis=1)


def pool_centers(features, times, intervals, valid):
    values = np.zeros((len(intervals), features.shape[1]), dtype=np.float32)
    mask = np.zeros(len(intervals), dtype=bool)
    indexes = []
    ticks = us(times)
    for k, (start, end) in enumerate(intervals):
        selected = np.flatnonzero((ticks >= start) & (ticks < end) & valid)
        indexes.append(selected.tolist())
        if len(selected):
            values[k] = features[selected].mean(axis=0)
            mask[k] = True
    return values, mask, indexes


def normalized_face(raw, width, height, valid):
    points = raw.reshape(-1, 468, 3).astype(np.float32).copy()
    points[:, :, 1] *= height / width  # x and y in the same image-width units.
    points -= points.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(np.sum(points[:, :, :2]**2, axis=2), axis=1))
    good = valid & (scale > 1e-8) & np.isfinite(points).all(axis=(1, 2))
    points[good] /= scale[good, None, None]
    points[~good] = 0
    return points.reshape(-1, 1404), good


def assemble(meta, raw, alignment, vad, visual, config):
    source = meta["source"]
    intervals = grid(source["duration_sec"], config["window_sec"])
    text = np.zeros((len(intervals), 768), dtype=np.float32)
    text_mask = np.zeros(len(intervals), dtype=bool)
    text_indexes = []
    for k, (left, right) in enumerate(intervals):
        weights, indices = [], []
        for word in alignment:
            if not word["alignment_valid"]:
                continue
            a, b = us([word["start_sec"], word["end_sec"]])
            weight = max(0, min(right, b)-max(left, a))
            if weight:
                weights.append(weight); indices.append(word["word_index"])
        text_indexes.append(indices)
        if indices:
            text[k] = np.average(raw["word_text"][indices], axis=0, weights=weights)
            text_mask[k] = True
    audio_times = raw["audio_timestamps"]
    speech = np.zeros(len(audio_times), dtype=bool)
    audio_us = us(audio_times)
    for a, b in vad:
        speech |= (audio_us >= us(a)) & (audio_us < us(b))
    observed = np.isfinite(raw["audio"]).all(axis=1)
    audio, audio_mask, audio_indexes = pool_centers(raw["audio"], audio_times, intervals, observed & speech)
    observed_audio, observed_mask, observed_indexes = pool_centers(raw["audio"], audio_times, intervals, observed)
    normalized, geometric = normalized_face(raw["vision"], source["width"], source["height"], raw["vision_valid"])
    native_index = raw["vision_sample_indices"]
    if not np.array_equal(us(visual["source_pts"]), us(raw["source_video_pts"])):
        raise AssertionError("Quality and source PTS differ")
    face_valid = geometric & visual["image_quality_mask"][native_index]
    vision, vision_mask, vision_indexes = pool_centers(normalized, raw["vision_timestamps"], intervals, face_valid)
    positions = np.array([[w["char_start"], w["char_end"]] for w in alignment], dtype=np.int32)
    word_times = np.full((len(alignment), 2), -1, dtype=np.int64)
    word_valid = np.array([w["alignment_valid"] for w in alignment], dtype=bool)
    for i, w in enumerate(alignment):
        if w["alignment_valid"]:
            word_times[i] = us([w["start_sec"], w["end_sec"]])
    features = dict(text_feature=text, audio_feature=audio, vision_feature=vision,
                    text_mask=text_mask, audio_mask=audio_mask, vision_mask=vision_mask,
                    time_mask=np.ones(len(intervals), dtype=bool), time_index_us=intervals,
                    audio_observed_feature=observed_audio, audio_observed_mask=observed_mask,
                    # NumPy's platform-default integer width differs on Windows
                    # and Linux. Keep the published feature schema explicit.
                    text_token_feature=raw["text"], text_input_ids=raw["text_bert"][0].astype(np.int32),
                    text_token_mask=raw["text_bert"][1].astype(bool), token_to_word=raw["token_to_word"].astype(np.int32),
                    official_word_feature=raw["word_text"], official_word_char_offsets=positions,
                    official_word_time_us=word_times, official_word_time_mask=word_valid,
                    native_audio_time_us=us(audio_times), native_audio_speech_mask=speech,
                    native_vision_time_us=us(raw["vision_timestamps"]), native_vision_valid=face_valid,
                    native_vision_face_detected=raw["vision_valid"],
                    vision_sample_indices=native_index, source_video_pts_us=us(raw["source_video_pts"]),
                    source_video_frame_end_us=us(raw["source_video_frame_end"]))
    mapping = dict(text_official_word_indices=text_indexes, audio_native_feature_indices=audio_indexes,
                   audio_observed_native_feature_indices=observed_indexes,
                   vision_native_feature_indices=vision_indexes,
                   vision_source_frame_indices=[[int(native_index[j]) for j in indexes] for indexes in vision_indexes])
    lengths = dict(time=len(intervals), text_tokens=int(features["text_token_mask"].sum()),
                   official_words=len(alignment), aligned_official_words=int(word_valid.sum()),
                   text_valid_windows=int(text_mask.sum()), audio_valid_windows=int(audio_mask.sum()),
                   audio_observed_windows=int(observed_mask.sum()), vision_valid_windows=int(vision_mask.sum()),
                   native_audio_frames=len(audio_times), native_video_frames=len(raw["source_video_pts"]))
    return features, mapping, lengths


def validate_arrays(arrays):
    for name in ("text", "audio", "vision"):
        feature = arrays[name+"_feature"]; mask = arrays[name+"_mask"]
        assert len(feature) == len(mask) == len(arrays["time_mask"])
        assert np.isfinite(feature).all() and np.all(feature[~mask] == 0)
    assert np.all(arrays["time_index_us"][:, 1] > arrays["time_index_us"][:, 0])
    assert np.all(arrays["time_index_us"][1:, 0] == arrays["time_index_us"][:-1, 1])
    assert np.all(arrays["official_word_time_us"][~arrays["official_word_time_mask"]] == -1)
    trusted = arrays["official_word_time_us"][arrays["official_word_time_mask"]]
    if len(trusted):
        assert np.all(trusted[:, 0] >= 0) and np.all(trusted[:, 1] > trusted[:, 0])
        assert np.all(trusted[:, 1] <= arrays["time_index_us"][-1, 1])
        assert np.all(trusted[1:, 0] >= trusted[:-1, 0])


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT/"config/pipeline.json")
    parser.add_argument("--input-dir", type=Path, default=ROOT/"evidence", help="Existing media and visual audit directory")
    parser.add_argument("--output-dir", type=Path, default=OUT, help="Build into a separate directory for validation before publication")
    parser.add_argument("--asr", type=Path, help="Optional replacement ASR audit")
    parser.add_argument("--native-dir", type=Path, default=ROOT/"native", help="Native extraction inputs")
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    input_dir = args.input_dir.resolve()
    asr_path = args.asr.resolve() if args.asr else input_dir / "asr_audit.json"
    config = read(args.config)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir('bert')), local_files_only=True)
    asr = read(asr_path)
    audits = {s["sample_id"]: s for s in asr["samples"]}
    media = {s["sample_id"]: s for s in read(input_dir / "media_audit.json")["samples"]}
    with (ROOT / "data/inventory_100.csv").open(encoding="utf-8-sig", newline="") as f:
        inventory = list(csv.DictReader(f))
    folders = {}
    for p in sorted(args.native_dir.resolve().glob("*/metadata.json")):
        meta = read(p)
        if meta["source"]["sample_id"] in folders:
            raise AssertionError("Duplicate original sample")
        folders[meta["source"]["sample_id"]] = (p.parent, meta)
    assert len(inventory) == len(folders) == len(audits) == len(media) == 100
    OUT.mkdir(parents=True, exist_ok=True)
    quality, alignments, summaries, feature_sets = [], [], [], []
    for record in inventory:
        sid = record["sample_id"]
        folder, meta = folders[sid]
        source = meta["source"]
        assert source["text"] == record["text"] and float(source["label"]) == float(record["label"])
        source_hash = sha(ROOT / source["video_path"])
        assert source_hash == source["sha256"] == media[sid]["source_sha256"]
        if audits[sid].get("status") in ("completed", "success", "ok"):
            assert source_hash == audits[sid]["source_sha256"]
            assert audits[sid]["audio_sha256"] == sha(folder / "audio_16k.wav")
        words = read(folder / "words.json")
        flags, reasons, metrics, pairs, owners, asr_owners, vad = diagnostics(words, audits[sid], config)
        alignment = align_words(words, audits[sid], flags, pairs, owners, asr_owners, vad, source["duration_sec"], config)
        with np.load(folder / "features.npz", allow_pickle=False) as npz:
            raw = {k: npz[k] for k in npz.files}
        visual_path = input_dir/"visual_quality"/(folder.name+".npz")
        visual_record = read(visual_path.with_suffix(".json"))
        assert visual_record["signature"]["source_sha256"] == source_hash
        assert visual_record["signature"]["config"] == config["vision"]
        assert visual_record["signature"]["code_sha256"] in {read(ROOT/"config/source_versions.json")["visual_quality.py"], sha(BASE/"visual_quality.py")}
        assert visual_record["npz_sha256"] == sha(visual_path)
        with np.load(visual_path, allow_pickle=False) as npz:
            visual = {k: npz[k] for k in npz.files}
        arrays, mapping, lengths = assemble(meta, raw, alignment, vad, visual, config)
        tokenized = tokenizer(source["text"], return_offsets_mapping=True, truncation=False)
        assert np.array_equal(np.array(tokenized["input_ids"]), raw["text_bert"][0])
        arrays["token_char_offsets"] = np.array(tokenized["offset_mapping"], dtype=np.int32)
        arrays["text_global_feature"] = raw["text"][0].copy()
        audio_stats = audits[sid].get("audio_stats", {})
        if "Q3" in flags or float(audio_stats.get("peak", 0)) == 0 or float(audio_stats.get("clipped_fraction", 0)) > config["quality"]["clip_fraction_max"]:
            arrays["audio_mask"][:] = False
            arrays["audio_feature"][:] = 0
            arrays["native_audio_speech_mask"][:] = False
            lengths["audio_valid_windows"] = 0
            mapping["audio_native_feature_indices"] = [[] for _ in mapping["audio_native_feature_indices"]]
        validate_arrays(arrays)
        destination = OUT / folder.name
        destination.mkdir(exist_ok=True)
        np.savez_compressed(destination/"features.npz", **arrays)
        qrow = dict(sample_id=sid, key=folder.name, quality_flag=flags[0], quality_flags=flags,
                    reasons=reasons, metrics=metrics, manual_status="pending", evidence_status="model_only",
                    visual_flags=(["V0_NO_DETECTED_FACE"] if not raw["vision_valid"].any() else [])
                                 + (["V1_FRAME_QUALITY_PROXY"] if not visual["image_quality_mask"].all() else []))
        arow = dict(sample_id=sid, key=folder.name, time_basis="official_edit_list_presentation_seconds",
                    words=alignment, window_source_indices=mapping, manual_status="pending")
        per_meta = dict(schema_version="q1-sample/2.0", sample_id=sid, video_id=source["video_id"],
                        clip_id=source["clip_id"], key=folder.name, duration=source["duration_sec"],
                        official_text=source["text"], label=source["label"], annotation=source["annotation"],
                        asr_text=audits[sid].get("asr_text", ""), quality_flag=flags[0], quality_flags=flags,
                        valid_length=lengths, tokens=meta["tokens"], time_unit="microsecond",
                        presentation_policy="honor_edit_list", original=source,
                        source_sha256=source_hash, v1_feature_path=Path(os.path.relpath(folder/"features.npz", ROOT)).as_posix(),
                        v1_feature_sha256=sha(folder/"features.npz"), feature_sha256=sha(destination/"features.npz"),
                        alignment_info="alignment.json", quality_info="quality.json",
                        media_audit_reference=Path(os.path.relpath(input_dir/"media_audit.json", destination)).as_posix()+"#"+sid,
                        config_sha256=sha(args.config), manual_validation="pending")
        write(destination/"metadata.json", per_meta)
        write(destination/"alignment.json", arow)
        write(destination/"quality.json", qrow)
        quality.append(qrow); alignments.append(arow)
        summaries.append(dict(sample_id=sid, key=folder.name, video_id=source["video_id"], clip_id=source["clip_id"],
                              duration_sec=source["duration_sec"], quality_flag=flags[0],
                              quality_flags="|".join(flags), language=metrics["language"],
                              language_probability=metrics["language_probability"],
                              official_asr_match_ratio=metrics["official_match_ratio"],
                              vad_speech_sec=metrics["vad_speech_sec"], **lengths,
                              original_face_frames=int(raw["vision_valid"].sum()),
                              visual_flags="|".join(qrow["visual_flags"]), manual_status="pending"))
        feature_sets.append(arrays)
    write(OUT/"quality.json", dict(schema_version="q1-quality/2.0", samples=quality,
                                  threshold_status=config["threshold_status"]))
    write(OUT/"alignment.json", dict(schema_version="q1-alignment/2.0", samples=alignments))
    with (OUT/"summary_100.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0])); writer.writeheader(); writer.writerows(summaries)
    comparison = []
    for qrow, arow in zip(quality, alignments):
        sid = qrow["sample_id"]
        source = folders[sid][1]["source"]
        supported_indexes = set(j for w in arow["words"] if w["alignment_valid"] for j in w["asr_word_indices"])
        # Correspondence and timestamp trust are different: unmatched below means not trusted for temporal fusion.
        comparison.append(dict(sample_id=sid, official_text=source["text"], asr_text=audits[sid].get("asr_text", ""),
            quality_flags="|".join(qrow["quality_flags"]), language=audits[sid].get("language"),
            ordered_match_ratio=qrow["metrics"]["official_match_ratio"],
            official_lexically_unmatched_words=" | ".join(w["word"] for w in arow["words"] if w["normalized"] and not w["lexical_match_complete"]),
            asr_lexically_unmatched_words=" | ".join(w["word"].strip() for j,w in enumerate(audits[sid].get("words", []))
                if j not in set(n for r in arow["words"] for n in r["asr_word_indices"])),
            official_words_without_trusted_time=" | ".join(w["word"] for w in arow["words"] if not w["alignment_valid"]),
            asr_words_not_used_as_time_anchors=" | ".join(w["word"].strip() for j,w in enumerate(audits[sid].get("words", [])) if j not in supported_indexes),
            matched_word_links=json.dumps([dict(official_index=w["word_index"], official_word=w["word"],
                 asr_indices=w["asr_word_indices"], start=w["start_sec"], end=w["end_sec"], trusted_time=w["alignment_valid"])
                 for w in arow["words"]], ensure_ascii=False),
            conclusion="automatic_candidate_requires_manual_review", actual_text_input="official_text"))
    with (OUT/"text_comparison_100.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0])); writer.writeheader(); writer.writerows(comparison)
    write(OUT/"text_comparison_100.json", dict(schema_version="q1-text-comparison/2.0", samples=comparison))
    max_len = max(len(a["time_mask"]) for a in feature_sets)
    packed = {"sample_id": np.array([s["sample_id"] for s in summaries]),
              "valid_length": np.array([s["time"] for s in summaries], dtype=np.int32),
              "official_label": np.array([folders[s["sample_id"]][1]["source"]["label"] for s in summaries], dtype=np.float64)}
    for name in ("text_feature", "audio_feature", "vision_feature", "text_mask", "audio_mask",
                 "vision_mask", "time_mask", "time_index_us", "audio_observed_feature", "audio_observed_mask"):
        shape = (100, max_len) + feature_sets[0][name].shape[1:]
        fill = -1 if name == "time_index_us" else 0
        packed[name] = np.full(shape, fill, dtype=feature_sets[0][name].dtype)
        for i, array in enumerate(feature_sets):
            packed[name][i, :len(array[name])] = array[name]
    np.savez_compressed(OUT/"features_100_padded.npz", **packed)
    write(OUT/"feature_definitions.json", dict(
        schema_version="q1-feature-definitions/2.0", text=dict(dim=768, model="google-bert/bert-base-uncased",
        source="official_text_only", level="last_hidden_state contextual semantic proxy; not calibrated sentiment"),
        audio=dict(dim=25, library="openSMILE", set="eGeMAPSv02", level="LowLevelDescriptors",
                   names=meta["audio_feature_names"]),
        vision=dict(dim=1404, landmarks=468, feature="per-frame centered and 2D-RMS-scaled FaceMesh geometry",
                    names=meta["vision_feature_names"], speaker_identity_verified=False),
        masks=dict(native_audio_speech_mask="quality-gated usable speech; original VAD remains in asr_audit.json",
                   audio_observed_mask="physical finite acoustic observation; not speech or emotional neutrality",
                   text_token_mask="existing BERT token; independent from temporal validity",
                   text_mask="official-text feature has a trusted candidate time in this window",
                   time_mask="real presentation window rather than batch padding")))
    assert int(packed["time_mask"].sum()) == sum(s["time"] for s in summaries)
    counts = collections.Counter(s["quality_flag"] for s in summaries)
    report = dict(schema_version="q1-build-report/2.0", sample_count=100, failed=0,
                  primary_quality_counts=dict(counts), quality_flags_are_model_candidates=True,
                  manual_review_count=0, time_windows=int(packed["time_mask"].sum()),
                  max_windows=max_len, total_official_words=sum(s["official_words"] for s in summaries),
                  aligned_official_words=sum(s["aligned_official_words"] for s in summaries),
                  total_duration_sec=sum(s["duration_sec"] for s in summaries),
                  source_hashes_verified=100, samples_with_no_face=sum(s["original_face_frames"] == 0 for s in summaries),
                  padded_shapes={k:list(v.shape) for k,v in packed.items()}, config=config,
                  code_sha256=sha(__file__), inputs_sha256={p.name:sha(p) for p in
                     (asr_path, input_dir/"media_audit.json", ROOT/"data/inventory_100.csv")})
    write(OUT/"build_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
