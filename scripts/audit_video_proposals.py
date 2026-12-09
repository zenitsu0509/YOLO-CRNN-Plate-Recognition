"""Count labeled video boxes before and after single-frame acceptance checks."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou

from .evaluate_plate_tracks import COORDS, assignments, load_rows
from .plate_detection import PlateDetector
from .plate_reader import PlateReader


def audit(source, labels, detector, reader, mode="multiview"):
    if not labels:
        raise ValueError("Provide at least one labeled box")
    by_frame = defaultdict(list)
    counts = {}
    for row in labels:
        frame = int(row["frame"])
        if frame < 0:
            raise ValueError("Frame numbers must be nonnegative")
        by_frame[frame].append(row)
        tally = counts.setdefault(row["track_id"], dict(labeled=0, proposed=0, accepted=0))
        tally["labeled"] += 1

    capture = cv2.VideoCapture(str(source))
    try:
        for frame_number in range(max(by_frame) + 1):
            if not capture.grab():
                raise ValueError(f"Cannot read source frame {frame_number}")
            if frame_number not in by_frame:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode labeled frame {frame_number}")
            refs = by_frame[frame_number]
            truth = torch.tensor([[float(row[k]) for k in COORDS] for row in refs])
            proposals = detector.read(frame, reader, mode)
            accepted = [d for d in proposals if d.decision != "rejected"]
            for stage, detections in (("proposed", proposals), ("accepted", accepted)):
                if detections:
                    boxes = torch.tensor([d.bbox for d in detections])
                    for i, _ in assignments(box_iou(truth, boxes).numpy(), 0.5):
                        counts[refs[i]["track_id"]][stage] += 1
    finally:
        capture.release()
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--small-yellow-plates", action="store_true",
                        help="Audit the additional views before temporal confirmation")
    args = parser.parse_args()
    report = audit(args.source, load_rows(args.labels), PlateDetector(),
                   PlateReader("models/best_plate_ocr_model.pth"),
                   mode="small-yellow" if args.small_yellow_plates else "multiview")
    print(json.dumps(report, indent=2))
