"""Native MMSA-FET extraction used by the successful 100-clip batch."""
from pathlib import Path
from platform_tools import media_tool, model_dir
import argparse
import csv
import json
import os
import re
import subprocess
import time
import traceback

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from MSA_FET import FeatureExtractionTool
from ctc_transcript import prepare_words


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def forced_align(processor, model, waveform, transcript, audio_offset):
    """Preserve source words; uppercase/strip punctuation only for the CTC target."""
    words = prepare_words(transcript)
    chars, char_word = [], []
    for word in words:
        if not word["alignment_valid"]:
            continue
        if chars:
            chars.append("|")
            char_word.append(-1)
        normalized = word["normalized"].replace(" ", "|")
        chars.extend(normalized)
        char_word.extend([word["word_index"]] * len(normalized))
    vocab = processor.tokenizer.get_vocab()
    unknown = sorted(set(chars) - set(vocab))
    if unknown:
        raise ValueError(f"Unsupported CTC characters: {unknown}")
    target_ids = [vocab[c] for c in chars]
    inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.log_softmax(logits, dim=-1).to(torch.float32)
    targets = torch.tensor([target_ids], dtype=torch.int64)
    path, scores = AF.forced_align(probabilities, targets, blank=processor.tokenizer.pad_token_id)
    spans = AF.merge_tokens(path[0], scores[0].exp(), blank=processor.tokenizer.pad_token_id)
    assert [s.token for s in spans] == target_ids
    step = model.config.inputs_to_logits_ratio / 16000
    for word in words:
        if not word["alignment_valid"]:
            continue
        parts = [s for s, index in zip(spans, char_word) if index == word["word_index"]]
        word["start_sec"] = parts[0].start * step + audio_offset
        word["end_sec"] = parts[-1].end * step + audio_offset
        word["ctc_mean_score"] = float(np.mean([float(s.score) for s in parts]))
    # Non-speech positions retain their original text features. Zero-width
    # anchors are for ordering only, not estimates of a spoken event.
    anchor = next(w["start_sec"] for w in words if w["alignment_valid"])
    for word in words:
        if word["alignment_valid"]:
            anchor = word["end_sec"]
        else:
            word.update(start_sec=anchor, end_sec=anchor, ctc_mean_score=None)
    greedy = processor.batch_decode(torch.argmax(logits, dim=-1))[0]
    return words, greedy, step


def low_score(word):
    score = word.get("ctc_mean_score")
    return score is not None and score < 0.1


def pool_intervals(features, times, intervals, valid=None):
    if valid is None:
        valid = np.ones(len(features), dtype=bool)
    pooled = np.zeros((len(intervals), features.shape[1]), dtype=np.float32)
    mask = np.zeros(len(intervals), dtype=bool)
    counts = np.zeros(len(intervals), dtype=np.int32)
    for i, word in enumerate(intervals):
        selection = (times >= word["start_sec"]) & (times < word["end_sec"]) & valid
        counts[i] = selection.sum()
        if counts[i]:
            pooled[i] = features[selection].mean(axis=0)
            mask[i] = True
    return pooled, mask, counts


def run_one(record, processor, align_model, results):
    start_time = time.perf_counter()
    tag = record["selection"]
    out = results / tag
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT/'config/extraction.json').read_text('utf-8'))
    config['text']['pretrained'] = str(model_dir('bert'))
    write_json(out / "config.json", config)
    fet = FeatureExtractionTool(config, tmp_dir=out / "tmp", log_dir=out / "logs", verbose=1)
    video = ROOT / record["video_path"]
    features = fet.run_single(in_file=video, text=record["text"])
    audio = np.asarray(features["audio"], dtype=np.float32)
    vision = np.asarray(features["vision"], dtype=np.float32)
    text = np.asarray(features["text"], dtype=np.float32)
    audio_offset = record["audio_start_sec"] - record["video_start_sec"]
    # These selected clips have a zero origin; offsets are retained explicitly.
    assert record["video_start_sec"] == 0, "Nonzero video PTS needs explicit resampling-origin handling."
    audio_times = np.asarray(fet.audio_extractor.get_timestamps()) + audio_offset
    vision_times = np.asarray(fet.video_extractor.get_timestamps())
    vision_valid = fet.video_extractor.valid_mask.copy()
    source_video_pts = np.asarray(fet.video_extractor.source_frame_pts_sec)
    source_video_frame_end = np.asarray(fet.video_extractor.source_frame_end_sec)
    decoded_video_end = float(source_video_frame_end.max())
    assert len(vision) == len(source_video_pts)
    assert np.all(np.diff(vision_times) >= 0)
    word_ids = np.array([-1 if x is None else x for x in fet.text_extractor.get_word_ids(record["text"])])
    assert len(word_ids) == len(text)
    token_ids = features["text_bert"][0].astype(np.int64)
    split_token_ids = fet.text_extractor.tokenizer(record["text"].split(), is_split_into_words=True)["input_ids"]
    assert token_ids.tolist() == split_token_ids, "Raw-text and word-split tokenization disagree."
    assert set(word_ids) - {-1} == set(range(len(record["text"].split())))
    tokens = fet.text_extractor.tokenizer.convert_ids_to_tokens(token_ids.tolist())
    sf_input = out / "audio_16k.wav"
    subprocess.run([str(media_tool('ffmpeg')), "-v", "error", "-i", str(video),
                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-y", str(sf_input)], check=True)
    waveform, sr = sf.read(sf_input, dtype="float32")
    assert sr == 16000
    words, greedy, time_step = forced_align(processor, align_model, waveform, record["text"], audio_offset)
    word_text = np.stack([text[word_ids == i].mean(axis=0) for i in range(len(words))])
    word_audio, audio_mask, audio_count = pool_intervals(audio, audio_times, words)
    word_vision, vision_mask, vision_count = pool_intervals(vision, vision_times, words, vision_valid)
    for i, w in enumerate(words):
        w["audio_frames"] = int(audio_count[i])
        w["valid_face_frames"] = int(vision_count[i])
        w["review_flag"] = (w["alignment_kind"] if not w["alignment_valid"] else
                            "number_pronunciation_needs_review" if w["alignment_kind"] == "number_expansion" else
                            "low_ctc_score" if low_score(w) else "not_manually_verified")
    for name, array in [("text", text), ("audio", audio), ("vision", vision),
                        ("word_text", word_text), ("word_audio", word_audio), ("word_vision", word_vision)]:
        assert array.ndim == 2 and array.shape[0] > 0 and np.isfinite(array).all(), name
    assert len(vision_valid) == len(vision_times) == len(vision)
    assert len(audio_times) == len(audio)
    assert all(0 <= w["start_sec"] <= w["end_sec"] <= record["duration_sec"] + 0.03 for w in words)
    assert all((w["end_sec"] > w["start_sec"]) == w["alignment_valid"] for w in words)
    assert all(a["end_sec"] <= b["start_sec"] + 1e-9 for a, b in zip(words, words[1:]))
    np.savez_compressed(out / "features.npz", text=text, audio=audio, vision=vision,
                        text_bert=features["text_bert"], token_to_word=word_ids,
                        audio_timestamps=audio_times, vision_timestamps=vision_times,
                        vision_valid=vision_valid, vision_sample_indices=fet.video_extractor.frame_indices,
                        source_video_pts=source_video_pts,
                        source_video_frame_end=source_video_frame_end,
                        word_text=word_text, word_audio=word_audio, word_vision=word_vision,
                        word_audio_valid=audio_mask, word_vision_valid=vision_mask,
                        word_alignment_valid=np.array([w["alignment_valid"] for w in words], dtype=bool),
                        word_timestamps=np.array([[w["start_sec"], w["end_sec"]] for w in words]))
    write_json(out / "words.json", words)
    with (out / "word_alignment.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(words[0]))
        writer.writeheader()
        writer.writerows(words)
    metadata = dict(source=record, tokens=tokens,
                    audio_feature_names=fet.audio_extractor.get_feature_names(),
                    vision_feature_names=fet.video_extractor.get_feature_names(),
                    alignment_method="facebook/wav2vec2-base-960h + torchaudio.functional.forced_align",
                    alignment_step_sec=time_step, alignment_review="automatic_estimates_not_manually_verified",
                    ctc_score_meaning="Mean aligned character emission score; not calibrated timestamp confidence.",
                    review_threshold="ctc_mean_score < 0.1 is only a triage heuristic, not a measured accuracy criterion.",
                    normalized_transcript=" ".join(w["normalized"] for w in words if w["normalized"]),
                    greedy_asr_for_review=greedy,
                    text_preprocessing="Original transcript encoded unchanged with BERT; CTC uppercase, punctuation normalization, and explicit number pronunciations recorded per word. Bracketed metadata and punctuation-only positions have zero-width anchors, no CTC score, and false alignment/audio/vision masks.",
                    alignment_schema="ctc-v2-original-text-preserved",
                    video_time_basis="Native decoded frames without fps resampling; timestamps read from ffprobe best_effort_timestamp_time.",
                    decoded_video_end_sec=decoded_video_end,
                    decoded_audio_duration_sec=len(waveform) / sr,
                    pooling="Average valid audio window centers and native video frame PTS in [word_start, word_end); empty interval gives zeros and false mask.",
                    source_frame_mapping="vision_sample_indices are zero-based native decoded frame indices; source_video_pts preserves source timestamps.")
    write_json(out / "metadata.json", metadata)
    # Reopen the deliverable, not just the in-memory result.
    with np.load(out / "features.npz", allow_pickle=False) as saved:
        assert np.array_equal(saved["vision_valid"], vision_valid)
        assert saved["word_text"].shape[0] == len(words)
    elapsed = time.perf_counter() - start_time
    summary = dict(selection=tag, sample_id=record["sample_id"], duration_sec=record["duration_sec"],
                   text_shape=list(text.shape), audio_shape=list(audio.shape), vision_shape=list(vision.shape),
                   words=len(words), word_audio_shape=list(word_audio.shape), word_vision_shape=list(word_vision.shape),
                   face_valid_frames=int(vision_valid.sum()), face_total_frames=len(vision_valid),
                   words_without_audio=int((~audio_mask).sum()), words_without_face=int((~vision_mask).sum()),
                   words_flagged_for_review=sum(low_score(w) for w in words),
                   non_speech_positions=sum(not w["alignment_valid"] for w in words),
                   number_expansions=sum(w["alignment_kind"] == "number_expansion" for w in words),
                   decoded_video_end_sec=decoded_video_end,
                   minimum_word_ctc_score=min(w["ctc_mean_score"] for w in words if w["ctc_mean_score"] is not None),
                   elapsed_sec=round(elapsed, 2), feature_file_bytes=(out / "features.npz").stat().st_size,
                   status="features_passed_alignment_needs_review", manual_alignment_review="pending")
    write_json(out / "summary.json", summary)
    prior_error = results / f"{tag}_error.json"
    if prior_error.exists():
        error_record = json.loads(prior_error.read_text(encoding="utf-8"))
        error_record["resolved_by_subsequent_success"] = True
        write_json(prior_error, error_record)
    print(json.dumps(summary, ensure_ascii=True), flush=True)
    return summary

