"""Locate failures in the five-view small-yellow pipeline on the original RideSafe window set."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou

from .evaluate_plate_tracks import assignments
from .evaluate_ridesafe_windows import CLIPS, WINDOW, reference_frames
from .plate_detection import PlateDetector, yellow_background
from .plate_reader import PlateReader


class ProposalAudit(PlateDetector):
    def candidates(self, image, *, small_yellow=False):
        self.views = []
        self.loose_views = []
        self.source_height, self.source_width = image.shape[:2]
        result = super().candidates(image, small_yellow=small_yellow)
        if len(self.views) != 5:
            raise ValueError("This audit expects the five small-yellow views")
        return result

    def single_view(self, image, size=640, confidence=0.5):
        # Keep the deployed pass unchanged. Rescan independently to check for boxes
        # hidden below the normal thresholds. The extra boxes never enter tracking.
        boxes = super().single_view(image, size, confidence)
        loose = super().single_view(image, size, 0.001)
        mirrored = len(self.views) == 4
        for output, store in ((boxes, self.views), (loose, self.loose_views)):
            coords = output[:, :4].clone()
            if mirrored:
                coords[:, [0, 2]] = self.source_width - coords[:, [2, 0]]
            coords[:, [1, 3]] *= self.source_height / image.shape[0]
            store.append(coords)
        return boxes


def matches(reference, predictions, threshold):
    if not len(reference) or not len(predictions):
        return 0
    return len(assignments(box_iou(reference, predictions).numpy(), threshold))


def audit(video, xml, detector, reader):
    capture = cv2.VideoCapture(str(video))
    try:
        start = (int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) - WINDOW) // 2
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if start < 0 or not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError(f"Cannot read {video}")
        frames = reference_frames(xml, start, width, height)
        counts = Counter()
        for frame in range(start, start + WINDOW):
            if not capture.grab():
                raise ValueError(f"Missing source frame {frame}")
            if frame not in frames:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(f"Undecodable source frame {frame}")
            truth = torch.tensor([[float(row[k]) for k in ("x1", "y1", "x2", "y2")]
                                  for row in frames[frame]], dtype=torch.float32).reshape(-1, 4)
            output = detector.read(image, reader, mode="small-yellow")
            raw = torch.cat(detector.views)
            loose = torch.cat(detector.loose_views)
            merged = torch.tensor([p.bbox for p in output]).reshape(-1, 4)
            accepted = torch.tensor([p.bbox for p in output if p.decision != "rejected"]).reshape(-1, 4)
            counts.update(annotated_frames=1, reference_boxes=len(truth), raw_boxes=len(raw),
                          reference_boxes_passing_yellow=sum(yellow_background(image, b) for b in truth),
                          raw_matches_iou_010=matches(truth, raw, .10), raw_matches_iou_050=matches(truth, raw, .50),
                          raw_boxes_at_conf_0001=len(loose), raw_matches_at_conf_0001=matches(truth, loose, .50),
                          merged_boxes=len(merged), merged_matches=matches(truth, merged, .50),
                          accepted_boxes=len(accepted), accepted_matches=matches(truth, accepted, .50))
    finally:
        capture.release()
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    detector = ProposalAudit()
    reader = PlateReader("models/best_plate_ocr_model.pth")
    reports = {name: audit(args.videos / (name + ".mp4"), args.annotations / (name + ".xml"), detector, reader)
               for name in CLIPS}
    totals = {k: sum(report[k] for report in reports.values()) for k in next(iter(reports.values()))}
    args.output.write_text(json.dumps(dict(cohort="original", clips=reports, totals=totals), indent=2) + "\n")
