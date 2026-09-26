"""Read-only native-frame quality proxies; original video and V1 are immutable."""
from pathlib import Path
from platform_tools import media_tool
import argparse
import hashlib
import json
import subprocess
import time

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
V1 = ROOT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--native-dir", type=Path, default=ROOT/"native")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"recomputed_evidence")
    args = parser.parse_args()
    out = args.output_dir.resolve() / "visual_quality"
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "config/pipeline.json").read_text("utf-8"))["vision"]
    summaries = []
    for p in sorted(args.native_dir.resolve().glob("*/metadata.json")):
        meta = json.loads(p.read_text("utf-8"))
        source = meta["source"]
        dst = out / (p.parent.name + ".npz")
        record = out / (p.parent.name + ".json")
        source_hash = sha(ROOT / source["video_path"])
        signature = dict(source_sha256=source_hash, config=config, code_sha256=sha(__file__))
        if not args.refresh and record.exists() and dst.exists():
            old = json.loads(record.read_text("utf-8"))
            if old.get("signature") == signature and old.get("npz_sha256") == sha(dst):
                summaries.append(old)
                continue
        with np.load(p.parent / "features.npz", allow_pickle=False) as arrays:
            pts = arrays["source_video_pts"].copy()
        w, h = config["quality_proxy_resolution"]
        command = [str(media_tool('ffmpeg')), "-v", "error", "-threads", "2",
                   "-i", str(ROOT / source["video_path"]), "-map", "0:v:0",
                   "-vf", f"scale={w}:{h}", "-fps_mode", "passthrough", "-pix_fmt", "gray",
                   "-f", "rawvideo", "pipe:1"]
        result = subprocess.run(command, capture_output=True, check=True)
        frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, h, w)
        if len(frames) != len(pts):
            raise ValueError(f"Native-frame mismatch: {source['sample_id']} {len(frames)} != {len(pts)}")
        blur = np.array([cv2.Laplacian(f, cv2.CV_32F).var() for f in frames], dtype=np.float32)
        brightness = frames.mean(axis=(1, 2)).astype(np.float32)
        good = ((blur >= config["blur_laplacian_variance_min"])
                & (brightness >= config["brightness_min"])
                & (brightness <= config["brightness_max"]))
        np.savez_compressed(dst, source_pts=pts, laplacian_variance=blur,
                            brightness=brightness, image_quality_mask=good)
        row = dict(sample_id=source["sample_id"], key=p.parent.name, signature=signature,
                   native_frame_count=len(pts), quality_pass_count=int(good.sum()),
                   npz_sha256=sha(dst), note="global-frame proxy; not face confidence, identity or occlusion truth")
        record.write_text(json.dumps(row, ensure_ascii=False, indent=2), "utf-8")
        summaries.append(row)
        print(f"{len(summaries):03d} {source['sample_id']} quality {good.sum()}/{len(good)}", flush=True)
    (out.parent / "visual_quality.json").write_text(json.dumps(dict(
        schema_version="q1-visual-quality/2.0", samples=summaries, updated_at=time.time()),
        ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    main()
