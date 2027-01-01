"""Run the configured detector backend(s) on one local image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.drone_agent.config import get_settings
from src.drone_agent.perception.detectors import PerceptionManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run YOLO, YOLO-World, or both on one image."
    )
    parser.add_argument("--image", required=True, help="Path to an image file.")
    parser.add_argument(
        "--frame-id",
        default=None,
        help="Optional frame identifier; defaults to the image filename.",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        raise SystemExit(f"Image file not found: {image_path}")

    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    # Ultralytics accepts OpenCV-style BGR NumPy arrays.
    frame = np.ascontiguousarray(rgb[:, :, ::-1])

    manager = PerceptionManager(get_settings())
    output = manager.detect(
        frame,
        frame_id=args.frame_id or image_path.stem,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
