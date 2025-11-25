from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Tuple

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stitch images into an MP4 video")
    parser.add_argument("--input-dir", type=Path, default=Path("SVO_MP4"), help="Folder with frames")
    parser.add_argument("--ext", type=str, default="png", help="Image extension, e.g. png/jpg (ignored if --glob is set)")
    parser.add_argument("--glob", type=str, default=None, help="Optional filename glob (e.g. 'left*.png'). Overrides --ext.")
    parser.add_argument("--fps", type=float, default=30.0, help="Frames per second")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path (defaults to <input>.mp4 in project root)")
    return parser.parse_args()


def sort_key(path: Path) -> List[object]:
    parts = re.split(r"(\d+)", path.stem)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def ensure_output(input_dir: Path, output: Path | None) -> Path:
    if output is not None:
        return output if output.suffix.lower() == ".mp4" else output.with_suffix(".mp4")
    return Path.cwd() / f"{input_dir.name}.mp4"


def main() -> None:
    args = parse_args()
    input_dir: Path = args.input_dir
    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {input_dir}")

    pattern = args.glob if args.glob else f"*.{args.ext}"
    images = sorted(input_dir.glob(pattern), key=sort_key)
    if not images:
        hint = args.glob if args.glob else f"*.{args.ext}"
        raise SystemExit(f"No '{hint}' files in {input_dir}")

    first = cv2.imread(str(images[0]), cv2.IMREAD_UNCHANGED)
    if first is None:
        raise SystemExit(f"Failed to read first image: {images[0]}")

    if first.ndim == 2:
        first = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
    elif first.ndim == 3 and first.shape[2] == 4:
        first = cv2.cvtColor(first, cv2.COLOR_BGRA2BGR)

    h, w = first.shape[:2]
    out_path = ensure_output(input_dir, args.output)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (w, h))
    if not vw.isOpened():
        raise SystemExit(f"Failed to open video writer for {out_path}")

    vw.write(first)
    for p in images[1:]:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        vw.write(img)

    vw.release()
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()


