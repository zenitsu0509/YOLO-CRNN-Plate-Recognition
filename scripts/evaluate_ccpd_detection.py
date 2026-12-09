"""Evaluate the bundled CCPD detector against the box encoded in each test filename."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou

from .plate_detection import PlateDetector


def evaluate(root, weights):
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise ValueError(f"No images found in {root}")
    detector = PlateDetector(weights)
    matched = predicted = 0
    manifest = hashlib.sha256()
    seen = set()
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Duplicate image content at {path.name}")
        seen.add(digest)
        manifest.update(f"{path.name}\t{digest}\n".encode())
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot decode {path.name}")
        corners = path.stem.split("-")[2].split("_")
        (x1, y1), (x2, y2) = [[int(v) for v in pair.split(",")] for pair in corners]
        height, width = image.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid reference box in {path.name}")
        boxes = detector.single_view(image, size=640, confidence=0.50)
        predicted += len(boxes)
        if len(boxes):
            truth = torch.tensor([[x1, y1, x2, y2]])
            matched += int(box_iou(boxes[:, :4], truth).max() >= 0.50)
    return dict(photos=len(files), annotated_plates=len(files), predictions=predicted,
                matched_boxes=matched, false_positives=predicted-matched, missed_plates=len(files)-matched,
                precision=matched/predicted if predicted else 0.0, recall=matched/len(files),
                iou_threshold=0.50, confidence=0.50, input_size=640,
                detector_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                sorted_filename_content_manifest_sha256=manifest.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.images, Path("models/yolov8_3e.pt"))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
