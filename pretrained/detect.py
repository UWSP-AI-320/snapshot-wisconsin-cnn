"""Stage 1: run MegaDetector on every image in the project index.

Writes pretrained/outputs/detections.json (MegaDetector's batch format).
Resumable: re-running picks up from the last checkpoint.

Usage: python pretrained/detect.py [--source DIR] [--limit N]
"""

import argparse
import json
import subprocess
import sys

from common import DEFAULT_SOURCE, DETECTIONS, OUT_DIR, load_index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    p.add_argument("--model", default="MDV5A")
    p.add_argument("--limit", type=int, default=None, help="first N images only (timing test)")
    p.add_argument("--out", default=str(DETECTIONS))
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = load_index()["file"].tolist()
    if args.limit:
        files = files[:args.limit]
    # Absolute paths in a list file; we strip the source prefix afterwards.
    list_file = OUT_DIR / "image_list.json"
    list_file.write_text(json.dumps([f"{args.source}/{f}" for f in files]))

    ckpt = OUT_DIR / "md_checkpoint.json"
    cmd = [sys.executable, "-m", "megadetector.detection.run_detector_batch",
           args.model, str(list_file), args.out,
           "--threshold", "0.05", "--checkpoint_frequency", "2000",
           "--checkpoint_path", str(ckpt), "--allow_checkpoint_overwrite",
           "--use_image_queue", "--loader_workers", "4", "--batch_size", "8"]
    if ckpt.exists():
        cmd += ["--resume_from_checkpoint", str(ckpt)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Wrote {args.out} for {len(files):,} images")


if __name__ == "__main__":
    main()
