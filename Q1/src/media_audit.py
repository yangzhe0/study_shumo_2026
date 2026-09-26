"""Read-only ISO BMFF edit-list and FFmpeg presentation-timeline audit.

The official default presentation remains authoritative. Ignoring edit lists is
diagnostic only; this module never changes, remuxes, or replaces source files.
Run from the package with python run.py audit-media.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from platform_tools import media_tool
import struct
import subprocess
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SCHEMA = "q1-media-audit/1.0"
AUDIT_REVISION = "2026-09-24.2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def boxes(stream, start, end):
    """Yield boxes without reading large mdat payloads into memory."""
    position = start
    while position + 8 <= end:
        stream.seek(position)
        size, kind = struct.unpack(">I4s", stream.read(8))
        header = 8
        if size == 1:
            raw = stream.read(8)
            if len(raw) != 8:
                raise ValueError("Truncated extended box header")
            size = struct.unpack(">Q", raw)[0]
            header = 16
        elif size == 0:
            size = end - position
        if size < header or position + size > end:
            raise ValueError(f"Invalid {kind!r} box at byte {position}")
        yield kind.decode("ascii", errors="replace"), position + header, position + size
        position += size


def fullbox_time(payload):
    version = payload[0]
    if version == 0:
        timescale, duration = struct.unpack_from(">II", payload, 12)
    elif version == 1:
        timescale, duration = struct.unpack_from(">IQ", payload, 20)
    else:
        raise ValueError(f"Unsupported time full-box version: {version}")
    if not timescale:
        raise ValueError("Zero timescale")
    return {"version": version, "timescale": timescale, "duration_ticks": duration,
            "duration_sec": duration / timescale}


def parse_elst(payload):
    version = payload[0]
    count = struct.unpack_from(">I", payload, 4)[0]
    offset, result = 8, []
    if version not in (0, 1):
        raise ValueError(f"Unsupported elst version {version}")
    for index in range(count):
        if version == 1:
            duration, media_time, rate_fixed = struct.unpack_from(">Qqi", payload, offset)
            offset += 20
        else:
            duration, media_time, rate_fixed = struct.unpack_from(">Iii", payload, offset)
            offset += 12
        result.append({"entry_index": index, "segment_duration_movie_ticks": duration,
                       "media_time_ticks": media_time, "media_rate_fixed_16_16": rate_fixed,
                       "media_rate": rate_fixed / 65536})
    return {"version": version, "entry_count": count, "entries": result}


def parse_iso_bmff(path):
    movie, tracks = None, []
    with path.open("rb") as stream:
        def payload(start, end):
            stream.seek(start)
            return stream.read(end - start)

        def parse_track(start, end):
            track = {"edits": []}

            def visit(a, b):
                for kind, low, high in boxes(stream, a, b):
                    if kind in ("mdia", "edts"):
                        visit(low, high)
                    elif kind == "tkhd":
                        raw = payload(low, high)
                        version = raw[0]
                        if version not in (0, 1):
                            raise ValueError("Unsupported tkhd version")
                        track["track_id"] = struct.unpack_from(">I", raw, 12 if version == 0 else 20)[0]
                        track["track_duration_movie_ticks"] = struct.unpack_from(
                            ">I" if version == 0 else ">Q", raw, 20 if version == 0 else 28)[0]
                    elif kind == "mdhd":
                        time = fullbox_time(payload(low, high))
                        track.update(media_timescale=time["timescale"],
                                     media_duration_ticks=time["duration_ticks"],
                                     media_duration_sec=time["duration_sec"])
                    elif kind == "hdlr":
                        track["handler"] = payload(low, high)[8:12].decode("ascii", errors="replace")
                    elif kind == "elst":
                        parsed = parse_elst(payload(low, high))
                        track["elst_version"] = parsed["version"]
                        track["edits"] = parsed["entries"]
            visit(start, end)
            return track

        for kind, low, high in boxes(stream, 0, path.stat().st_size):
            if kind != "moov":
                continue
            for subkind, a, b in boxes(stream, low, high):
                if subkind == "mvhd":
                    movie = fullbox_time(payload(a, b))
                elif subkind == "trak":
                    tracks.append(parse_track(a, b))
    if movie is None:
        raise ValueError("Movie header mvhd not found")
    for track in tracks:
        track["mapping_segments"], flags = [], []
        movie_start = 0
        for entry in track["edits"]:
            duration = entry["segment_duration_movie_ticks"]
            media_time = entry["media_time_ticks"]
            rate = entry["media_rate"]
            gap = media_time == -1
            supported = not gap and media_time >= 0 and rate == 1
            segment = {**entry, "movie_start_ticks": movie_start,
                       "movie_end_ticks": movie_start + duration,
                       "movie_start_sec": movie_start / movie["timescale"],
                       "movie_end_sec": (movie_start + duration) / movie["timescale"],
                       "kind": "empty_edit_gap" if gap else "media_edit",
                       "mapping_supported": supported,
                       "source_media_start_sec": media_time / track["media_timescale"] if not gap else None,
                       "source_media_end_sec": ((media_time / track["media_timescale"])
                                                + duration / movie["timescale"] * rate) if not gap else None}
            track["mapping_segments"].append(segment)
            movie_start += duration
            if gap:
                flags.append("empty_edit_gap")
            elif media_time < 0:
                flags.append("unsupported_negative_media_time")
            if rate != 1:
                flags.append("unsupported_media_rate")
            if duration == 0:
                flags.append("zero_duration_edit")
        if len(track["edits"]) > 1:
            flags.append("multiple_edit_entries_require_piecewise_mapping")
        track["single_offset_mapping_supported"] = (
            len(track["mapping_segments"]) == 1 and track["mapping_segments"][0]["mapping_supported"])
        track["edit_presentation_duration_sec"] = movie_start / movie["timescale"] if track["edits"] else None
        track["edit_presentation_duration_movie_ticks"] = movie_start if track["edits"] else None
        track["no_elst_mapping_rule"] = ("identity_in_seconds_from_track_media_origin; verify decoded PTS"
                                         if not track["edits"] else None)
        track["flags"] = sorted(set(flags))
    return {"movie": movie, "tracks": tracks,
            "mapping_equation": "media_tick = media_time_ticks + (movie_tick - movie_start_ticks) * media_timescale / movie_timescale * media_rate",
            "mapping_domain": "half-open movie edit segments; empty edits have no source media",
            "mapping_limit": "Equation maps movie to stored track media, not to the unavailable original full online video. Non-unit rates are retained but unsupported by the feature pipeline; multiple entries require piecewise handling."}


def numeric(value):
    if value is None or value == "N/A":
        return None
    return float(value)


def probe(path, executable, ignore_editlist):
    entries = ("format=start_time,duration,size:"
               "stream=index,id,codec_type,codec_name,time_base,start_pts,start_time,duration_ts,duration,"
               "nb_frames,nb_read_frames,sample_rate,channels,width,height,avg_frame_rate,r_frame_rate:"
               "frame=media_type,stream_index,best_effort_timestamp,best_effort_timestamp_time,pts,pts_time,"
               "duration,duration_time,nb_samples,pkt_pos")
    command = [str(executable), "-v", "warning", "-threads", "1"]
    if ignore_editlist:
        command += ["-ignore_editlist", "1"]
    command += ["-show_format", "-show_streams", "-show_frames", "-count_frames",
                "-show_entries", entries, "-of", "json", str(path)]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
    if completed.returncode:
        raise RuntimeError(f"ffprobe failed ({completed.returncode}): {completed.stderr[-3000:]}")
    data = json.loads(completed.stdout)
    streams = data.get("streams", [])
    for stream in streams:
        frames = [frame for frame in data.get("frames", []) if frame.get("stream_index") == stream["index"]]
        for frame_index, frame in enumerate(frames):
            frame["_audit_frame_index"] = frame_index
        timed = [(frame, numeric(frame.get("best_effort_timestamp_time", frame.get("pts_time")))) for frame in frames]
        timed = [(frame, time) for frame, time in timed if time is not None]
        summaries = {"decoded_frame_count": len(frames), "timed_frame_count": len(timed),
                     "first_decoded_pts_sec": None, "last_decoded_pts_sec": None,
                     "decoded_end_sec": None, "decoded_span_sec": None,
                     "pts_monotonic_nondecreasing": all(timed[i][1] <= timed[i + 1][1] for i in range(len(timed) - 1)),
                     "frame_timing_columns": ["decoded_frame_index", "pts_ticks", "pts_sec", "duration_sec", "source_packet_byte_position", "audio_sample_count"],
                     "frame_timing": []}
        if timed:
            starts, ends = [], []
            for frame, start in timed:
                duration = numeric(frame.get("duration_time"))
                if duration is None and stream["codec_type"] == "audio" and frame.get("nb_samples"):
                    duration = float(frame["nb_samples"]) / float(stream["sample_rate"])
                if duration is None and stream.get("avg_frame_rate") not in (None, "0/0"):
                    duration = float(1 / Fraction(stream["avg_frame_rate"]))
                starts.append(start)
                ends.append(start + (duration or 0))
                summaries["frame_timing"].append([
                    frame["_audit_frame_index"],
                    int(frame.get("best_effort_timestamp", frame.get("pts"))),
                    start, duration,
                    int(frame["pkt_pos"]) if frame.get("pkt_pos") not in (None, "N/A") else None,
                    int(frame["nb_samples"]) if "nb_samples" in frame else None])
            summaries.update(first_decoded_pts_sec=min(starts), last_decoded_pts_sec=max(starts),
                             decoded_end_sec=max(ends), decoded_span_sec=max(ends) - min(starts))
        if stream["codec_type"] == "audio":
            summaries["decoded_audio_sample_count"] = sum(int(frame.get("nb_samples", 0)) for frame in frames)
            summaries["decoded_audio_duration_from_samples_sec"] = summaries["decoded_audio_sample_count"] / int(stream["sample_rate"])
        stream["decoded"] = summaries
    return {"ignore_editlist": ignore_editlist, "purpose": "diagnostic_only" if ignore_editlist else "official_default_presentation",
            "format": data.get("format", {}), "streams": streams,
            "decoder_warnings": completed.stderr.strip()[:6000],
            "probe_options": command[1:-1]}


def correlate_decoder_timestamps(default_probe, stored_probe):
    """Match source packet positions; never infer decoder offset from elst alone.

    Audio frames trimmed by edit boundaries can share a packet but contain fewer
    samples, so exclude unequal-size audio frames from the affine-offset check.
    """
    result = []
    stored_streams = {stream["index"]: stream for stream in stored_probe["streams"]}
    for stream in default_probe["streams"]:
        other = stored_streams.get(stream["index"])
        if other is None:
            continue
        default_frames = stream["decoded"]["frame_timing"]
        stored_frames = other["decoded"]["frame_timing"]
        counts = Counter(row[4] for row in stored_frames)
        lookup = {row[4]: row for row in stored_frames if row[4] is not None and counts[row[4]] == 1}
        pairs, differences, cropped = [], [], 0
        for row in default_frames:
            stored = lookup.get(row[4])
            if stored is None:
                continue
            same_sample_count = row[5] == stored[5]
            pairs.append([row[0], stored[0], same_sample_count])
            if same_sample_count:
                differences.append(float(Fraction(other["time_base"]) * stored[1]
                                         - Fraction(stream["time_base"]) * row[1]))
            else:
                cropped += 1
        tolerance = float(Fraction(stream["time_base"]) + Fraction(other["time_base"]))
        result.append({"stream_index": stream["index"], "codec_type": stream["codec_type"],
                       "method": "same source packet byte position, unique in diagnostic decoded stream",
                       "pair_columns": ["default_frame_index", "stored_frame_index", "equal_audio_sample_count"],
                       "frame_pairs": pairs, "paired_frame_count": len(pairs),
                       "cropped_audio_frame_count": cropped,
                       "unpaired_default_frame_count": len(default_frames) - len(pairs),
                       "stored_pts_minus_default_pts_sec_min": min(differences) if differences else None,
                       "stored_pts_minus_default_pts_sec_max": max(differences) if differences else None,
                       "single_offset_observed_on_equal_size_frames": bool(differences) and max(differences) - min(differences) <= tolerance,
                       "interpretation": "Observed decoder PTS relation is distinct from declarative movie-to-track-media elst mapping. Packet positions provide provenance; cropped audio boundaries need sample-level trim accounting."})
    return result


def audit_one(row, workspace, executable, tool_version, previous, refresh):
    source = (workspace / row["video_path"]).resolve()
    digest = sha256(source)
    if (not refresh and previous and previous.get("source_sha256") == digest
            and previous.get("audit_revision") == AUDIT_REVISION
            and previous.get("ffprobe_version") == tool_version and previous.get("status") == "ok"):
        return previous, True
    entry = {key: row[key] for key in ("sample_id", "video_id", "clip_id")}
    entry.update(source_path=row["video_path"], source_sha256=digest,
                 source_size_bytes=source.stat().st_size, audit_revision=AUDIT_REVISION,
                 ffprobe_version=tool_version, audited_at_utc=datetime.now(timezone.utc).isoformat())
    try:
        entry["iso_bmff"] = parse_iso_bmff(source)
        entry["default_presentation"] = probe(source, executable, False)
        entry["full_stored_media"] = probe(source, executable, True)
        entry["decoder_timestamp_correspondence"] = correlate_decoder_timestamps(
            entry["default_presentation"], entry["full_stored_media"])
        flags = set()
        for track in entry["iso_bmff"]["tracks"]:
            flags.update(track["flags"])
            edit_duration = track["edit_presentation_duration_sec"]
            if edit_duration is not None and abs(edit_duration - entry["iso_bmff"]["movie"]["duration_sec"]) > 0.1:
                flags.add("movie_header_vs_edit_duration_mismatch")
        default_streams = {stream["index"]: stream for stream in entry["default_presentation"]["streams"]}
        for stream in entry["full_stored_media"]["streams"]:
            default = default_streams.get(stream["index"])
            if default and stream["decoded"]["decoded_frame_count"] != default["decoded"]["decoded_frame_count"]:
                flags.add("edit_list_changes_decoded_frame_count")
        if sha256(source) != digest:
            raise RuntimeError("Source file changed during read-only audit")
        entry.update(status="ok", flags=sorted(flags), source_unchanged=True)
    except Exception as exc:
        entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
    return entry, False


def save_report(path, report, rows):
    order = {row["sample_id"]: i for i, row in enumerate(rows)}
    report["samples"].sort(key=lambda entry: order.get(entry["sample_id"], len(order)))
    flags = Counter(flag for entry in report["samples"] for flag in entry.get("flags", []))
    report["summary"] = {"inventory_sample_count": len(rows), "audited_sample_count": len(report["samples"]),
                         "success_count": sum(entry["status"] == "ok" for entry in report["samples"]),
                         "error_count": sum(entry["status"] != "ok" for entry in report["samples"]),
                         "flag_counts": dict(flags)}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_csv(path, report):
    records = []
    for entry in report["samples"]:
        record = {key: entry.get(key) for key in ("sample_id", "video_id", "clip_id", "source_path", "source_sha256", "status")}
        record["presentation_policy"] = "honor_edit_list"
        record["full_stored_media_use"] = "diagnostic_only"
        record["flags"] = "|".join(entry.get("flags", []))
        if entry["status"] == "ok":
            record["movie_header_duration_sec"] = entry["iso_bmff"]["movie"]["duration_sec"]
            for mode, prefix in [("default_presentation", "official"), ("full_stored_media", "stored_diagnostic")]:
                for stream in entry[mode]["streams"]:
                    medium = stream["codec_type"]
                    record[f"{prefix}_{medium}_duration_declared_sec"] = stream.get("duration")
                    record[f"{prefix}_{medium}_start_pts_sec"] = stream["decoded"]["first_decoded_pts_sec"]
                    record[f"{prefix}_{medium}_decoded_span_sec"] = stream["decoded"]["decoded_span_sec"]
                    record[f"{prefix}_{medium}_decoded_frames"] = stream["decoded"]["decoded_frame_count"]
            for track in entry["iso_bmff"]["tracks"]:
                medium = {"vide": "video", "soun": "audio"}.get(track.get("handler"), track.get("handler", "unknown"))
                record[f"{medium}_elst_entry_count"] = len(track["edits"])
                record[f"{medium}_elst_duration_sec"] = track["edit_presentation_duration_sec"]
                record[f"{medium}_single_offset_mapping_supported"] = track["single_offset_mapping_supported"]
            for mapping in entry["decoder_timestamp_correspondence"]:
                medium = mapping["codec_type"]
                record[f"{medium}_observed_decoder_offset_min_sec"] = mapping["stored_pts_minus_default_pts_sec_min"]
                record[f"{medium}_observed_decoder_offset_max_sec"] = mapping["stored_pts_minus_default_pts_sec_max"]
        records.append(record)
    columns = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/inventory_100.csv")
    parser.add_argument("--ffprobe", type=Path, default=media_tool('ffprobe'))
    parser.add_argument("--output", type=Path, default=ROOT / "recomputed_evidence/media_audit.json")
    parser.add_argument("--sample-id", action="append", help="Audit only these exact IDs; preserve other completed rows")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    rows = list(csv.DictReader(args.inventory.open(encoding="utf-8-sig", newline="")))
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs in inventory")
    selected = [row for row in rows if not args.sample_id or row["sample_id"] in args.sample_id]
    if args.sample_id and len(selected) != len(set(args.sample_id)):
        raise ValueError("At least one --sample-id is not in the inventory")
    version = subprocess.check_output([str(args.ffprobe), "-version"], text=True, encoding="utf-8").splitlines()[0]
    old = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    old_entries = {entry["sample_id"]: entry for entry in old.get("samples", [])}
    report = {"schema_version": SCHEMA, "audit_revision": AUDIT_REVISION,
              "implementation_sha256": sha256(Path(__file__)),
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "presentation_policy": "honor_edit_list", "stored_media_policy": "diagnostic_only_never_replace_official_presentation",
              "inventory_path": str(args.inventory.resolve()), "inventory_sha256": sha256(args.inventory),
              "tool_versions": {"python": sys.version, "ffprobe": version},
              "time_axis": "official FFmpeg default presentation PTS in seconds; do not substitute container duration for decoded span",
              "samples": [old_entries[row["sample_id"]] for row in rows if row["sample_id"] in old_entries]}
    cached = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(audit_one, row, args.workspace, args.ffprobe, version,
                                   old_entries.get(row["sample_id"]), args.refresh): row for row in selected}
        for number, future in enumerate(as_completed(futures), 1):
            entry, reused = future.result()
            cached += int(reused)
            report["samples"] = [existing for existing in report["samples"] if existing["sample_id"] != entry["sample_id"]]
            report["samples"].append(entry)
            if not reused:
                save_report(args.output, report, rows)
            print(f"{number}/{len(selected)} {entry['sample_id']} {entry['status']} {'cached' if reused else 'audited'}", flush=True)
    report["last_run"] = {"selected_count": len(selected), "cache_hits": cached,
                          "finished_at_utc": datetime.now(timezone.utc).isoformat()}
    save_report(args.output, report, rows)
    save_csv(args.output.with_suffix(".csv"), report)
    print(json.dumps(report["summary"], ensure_ascii=False))
    print(str(args.output.resolve()))
    if report["summary"]["error_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
