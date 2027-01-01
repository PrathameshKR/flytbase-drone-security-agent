"""Benchmark configured detector backends on the same local image.

Each detector receives one warm-up inference, followed by repeated timed runs.
The summary reports median/mean/min inference latency separately from loading.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.drone_agent.config import get_settings
from src.drone_agent.perception.detectors import PerceptionManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark YOLO, YOLO-World, or both on one image."
    )
    parser.add_argument("--image", required=True, help="Path to an image file.")
    parser.add_argument(
        "--frame-id",
        default=None,
        help="Optional frame identifier; defaults to the image filename.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of timed inference runs per detector (default: 5).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of untimed warm-up runs per detector (default: 1).",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1.")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative.")

    image_path = Path(args.image)
    if not image_path.is_file():
        raise SystemExit(f"Image file not found: {image_path}")

    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    frame = np.ascontiguousarray(rgb[:, :, ::-1])

    manager = PerceptionManager(get_settings())
    summary = {
        "mode": manager.mode,
        "image": str(image_path),
        "image_shape": list(frame.shape),
        "warmup_runs_per_detector": args.warmup,
        "timed_runs_per_detector": args.runs,
        "detectors": {},
    }

    for name, detector in manager.detectors.items():
        # First access loads the model. The detector reports this separately.
        first_output = detector.detect(
            frame, frame_id=args.frame_id or image_path.stem
        )
        model_load_ms = first_output["model_load_ms"]

        for warmup_index in range(args.warmup):
            detector.detect(
                frame,
                frame_id=f"{args.frame_id or image_path.stem}_warmup_{warmup_index}",
            )

        timings = []
        last_output = first_output
        for run_index in range(args.runs):
            last_output = detector.detect(
                frame,
                frame_id=f"{args.frame_id or image_path.stem}_run_{run_index + 1}",
            )
            timings.append(last_output["inference_ms"])

        summary["detectors"][name] = {
            "model": last_output["model"],
            "model_load_ms": round(model_load_ms, 3),
            "inference_ms": {
                "median": round(statistics.median(timings), 3),
                "mean": round(statistics.mean(timings), 3),
                "min": round(min(timings), 3),
                "max": round(max(timings), 3),
                "all_runs": [round(value, 3) for value in timings],
            },
            "detection_count": last_output["detection_count"],
            "detections": last_output["detections"],
        }

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
