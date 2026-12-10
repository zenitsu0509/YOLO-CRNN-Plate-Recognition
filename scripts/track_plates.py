"""Track Indian number plates in constant-frame-rate video using ByteTrack."""
import argparse
import csv
import json
import math
import tempfile
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml

from .plate_detection import PlateDetector, yellow_background
from .plate_reader import PlateReader
from .reader_selection import COMMON_FORMAT
from .tiled_plate_detection import TiledPlateRecovery


@dataclass
class Track:
    first_frame: int
    last_frame: int
    observations: int = 0
    first_read: str = ""
    votes: Counter = field(default_factory=Counter)

    def observe(self, frame, text):
        self.last_frame = frame
        self.observations += 1
        if text:
            self.votes[text] += 1
            if not self.first_read:
                self.first_read = text

    @property
    def consensus(self):
        # Counter preserves insertion order, so the earliest reading wins ties.
        return self.votes.most_common(1)[0][0] if self.votes else ""


def association_score(detection, high_threshold):
    if detection.decision == "rejected":
        # Weak candidates can bridge an existing track via ByteTrack's second pass.
        below_high = np.nextafter(np.float32(high_threshold), np.float32(0))
        return min(detection.confidence, below_high)
    return max(detection.confidence, high_threshold)


class YellowPlateHistory:
    """Confirm weak yellow-plate proposals using adjacent sampled frames."""

    def __init__(self):
        self.previous = torch.empty((0, 4))

    def confirm(self, frame, detections):
        eligible = [
            detection for detection in detections
            if detection.confidence >= 0.05 and any(c.isalpha() for c in detection.text)
            and sum(c.isdigit() for c in detection.text) >= 2
            and yellow_background(frame, detection.bbox)
        ]
        boxes = torch.tensor([d.bbox for d in eligible], dtype=torch.float32).reshape(-1, 4)
        if len(self.previous) and len(boxes):
            overlap = box_iou(boxes, self.previous)
            for detection, support in zip(eligible, overlap.max(dim=1).values):
                if detection.decision == "rejected" and support >= 0.35:
                    detection.decision = "temporal"
                    if not COMMON_FORMAT.fullmatch(detection.text):
                        detection.text = ""
        self.previous = boxes


def track_video(source, output, stride, detector, reader, *, mode="multiview", on_progress=None):
    if stride < 1:
        raise ValueError("stride must be a positive integer")
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent)))
        stage = temp / "result"
        stage.mkdir()
        cap = cv2.VideoCapture(str(source))
        stack.callback(cap.release)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video or source FPS: {source}")
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        args = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
        # A valid OCR confirmation can start a track even when YOLO confidence is low.
        args.fuse_score = False
        tracker = BYTETracker(args, frame_rate=fps / stride)
        tiled = TiledPlateRecovery() if mode == "tiled" else None
        base_mode = "small-yellow" if tiled else mode
        history = YellowPlateHistory() if base_mode == "small-yellow" else None
        tracks = {}
        video = None
        frame_number = processed = 0
        started = time.perf_counter()
        with (stage / "observations.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "confidence", "decision", "text"])
            while cap.grab():
                if frame_number % stride == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise OSError(f"Cannot decode frame {frame_number}")
                    if video is None:
                        h, w = frame.shape[:2]
                        video = cv2.VideoWriter(str(stage / "annotated.mp4"),
                                                cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
                        if not video.isOpened():
                            raise OSError("Could not open the annotated MP4 for writing")
                        stack.callback(video.release)
                    detections = detector.read(frame, reader, base_mode)
                    if history is not None:
                        history.confirm(frame, detections)
                    if tiled is not None:
                        detections = tiled.read(frame, detector, reader, detections)
                    values = np.array([
                        [*d.bbox, association_score(d, args.track_high_thresh), 0] for d in detections
                    ], dtype=np.float32).reshape(-1, 6)
                    boxes = Boxes(values, frame.shape[:2])
                    for row in tracker.update(boxes):
                        track_id, index = int(row[4]), int(row[-1])
                        detection = detections[index]
                        if track_id not in tracks:
                            tracks[track_id] = Track(frame_number, frame_number)
                        track = tracks[track_id]
                        text = detection.text if detection.decision != "rejected" else ""
                        track.observe(frame_number, text)
                        coords = [round(v) for v in detection.bbox]
                        rows.writerow([frame_number, track_id, *coords, round(detection.confidence, 4),
                                       detection.decision, text])
                        x, y, right, bottom = coords
                        cv2.rectangle(frame, (x, y), (right, bottom), (40, 220, 80), 2)
                        cv2.putText(frame, f"#{track_id} {track.consensus}", (x, max(18, y - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 80), 2, cv2.LINE_AA)
                    video.write(frame)
                    processed += 1
                    if on_progress and (processed == 1 or processed % 5 == 0):
                        on_progress(frame_number + 1, total_frames)
                frame_number += 1
        if not processed:
            raise ValueError("The video has no decodable frames")
        video.release()
        elapsed = time.perf_counter() - started
        with (stage / "tracks.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(["track_id", "first_frame", "last_frame", "observations", "reads", "first_read", "voted_text"])
            for track_id, t in tracks.items():
                rows.writerow([track_id, t.first_frame, t.last_frame, t.observations,
                               sum(t.votes.values()), t.first_read, t.consensus])
        metrics = dict(detector_mode=mode, source_fps=fps, stride=stride, source_frames=frame_number, processed_frames=processed,
                       track_count=len(tracks), elapsed_seconds=elapsed, processed_fps=processed / elapsed)
        (stage / "run.json").write_text(json.dumps(metrics, indent=2) + "\n")
        stage.rename(output)
        return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth source frame")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--small-yellow-plates", action="store_true",
                        help="Use additional YOLO views and temporal confirmation for yellow registrations")
    modes.add_argument("--tiled-plates", action="store_true",
                       help="Experimental tiled detector for distant plates")
    args = parser.parse_args()
    mode = "tiled" if args.tiled_plates else "small-yellow" if args.small_yellow_plates else "multiview"
    metrics = track_video(args.source, args.output, args.stride, PlateDetector(),
                          PlateReader("models/best_plate_ocr_model.pth"),
                          mode=mode)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
