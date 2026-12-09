"""Evaluate full WitVix photos, counting missed plates and unmatched predictions."""
import argparse
import csv
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou

from .indian_ocr import OCRModel
from .plate_detection import PlateDetector, PlateResult


def match(results, truth):
    matches = {}
    if not results:
        return matches
    ious = box_iou(torch.tensor([r.bbox for r in results]), truth)
    for index in sorted(range(len(results)), key=lambda i: results[i].confidence, reverse=True):
        value, target = ious[index].max(0)
        if value >= 0.5:
            matches[int(target)] = results[index]
            ious[:, target] = -1
    return matches


def miss_reason(boxes, truth):
    if not len(boxes):
        return "no_candidate_at_iou_0.10"
    overlap = box_iou(boxes[:, :4], truth[None])[:, 0]
    scores = boxes[overlap >= 0.5, 4]
    if len(scores):
        return "below_score_0.50" if scores.max() < 0.5 else "duplicate_match_competition"
    if overlap.max() >= 0.1:
        return "partial_overlap_below_iou_0.50"
    return "no_candidate_at_iou_0.10"


def evaluate(detector, reader, mode, photos, root, light):
    total = predicted = matched = exact = proposals = visual_boxes = visual_matches = 0
    reasons = Counter()
    by_layout = defaultdict(Counter)
    by_light = defaultdict(Counter)
    elapsed = []
    for name, rows in sorted(photos.items()):
        image = cv2.imread(str(root / "images" / name))
        if image is None:
            raise ValueError(f"Unreadable vehicle photo: {name}")
        truth = torch.tensor([[float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")] for r in rows])
        start = time.perf_counter()
        candidates = detector.read(image, reader, mode)
        elapsed.append(time.perf_counter() - start)
        results = [r for r in candidates if r.decision != "rejected"]
        yolo = [r for r in candidates if r.decision == "yolo"]
        matches = match(results, truth)
        visual_matches += len(match(yolo, truth))
        visual_boxes += len(yolo)
        proposals += len(candidates)
        total += len(rows)
        predicted += len(results)
        matched += len(matches)
        weak = None
        for i, row in enumerate(rows):
            located = i in matches
            correct = located and matches[i].text == row["plate_text"]
            exact += correct
            for bucket in (by_layout[row["layout"]], by_light[light[name]]):
                bucket.update(total=1, matched=int(located), exact=int(correct))
            if mode == "baseline" and not located:
                if weak is None:
                    weak = detector.single_view(image, confidence=0.01)
                reasons[miss_reason(weak, truth[i])] += 1

    summary = {"photos": len(photos), "annotated_plates": total, "detected_boxes": predicted,
               "iou_threshold": 0.5, "matched_boxes": matched, "false_positives": predicted - matched,
               "missed_plates": total - matched, "precision": matched / predicted if predicted else 0,
               "recall": matched / total, "detected_and_read_exactly": exact,
               "end_to_end_exact_match": exact / total, "candidate_boxes": proposals,
               "visual_only_boxes": visual_boxes, "visual_only_matches": visual_matches,
               "layout": dict(by_layout), "light": dict(by_light),
               "median_detector_and_ocr_ms": round(1000 * statistics.median(elapsed), 1)}
    if mode == "baseline":
        summary.update(detector_confidence=0.5, missed_at_baseline=dict(reasons))
    return summary


def audit_views(detector, photos, root):
    """Compare one change at a time at the historical confidence and overlap thresholds."""
    counts = defaultdict(Counter)
    for name, rows in sorted(photos.items()):
        image = cv2.imread(str(root / "images" / name))
        truth = torch.tensor([[float(r[k]) for k in ("x_min", "y_min", "x_max", "y_max")] for r in rows])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        views = [("original_640", image, 640, 0.5), ("original_640_conf_0.12", image, 640, 0.12),
                 ("original_960", image, 960, 0.5), ("negative_640", cv2.bitwise_not(image), 640, 0.5),
                 ("gray_negative_640", cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2BGR), 640, 0.5)]
        for label, pixels, size, cutoff in views:
            boxes = detector.single_view(pixels, size, cutoff)
            predictions = [PlateResult(tuple(b[:4].tolist()), float(b[4]), "", "yolo") for b in boxes]
            matched = match(predictions, truth)
            counts[label].update(plates=len(truth), matched=len(matched), false_positives=len(boxes)-len(matched))
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witvix-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--partition", choices=["validation", "test"], default="test")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_plate_ocr_model.pth"))
    parser.add_argument("--reader", choices=["crnn", "combined"])
    parser.add_argument("--detector", choices=["baseline", "multiview", "compare"], default="baseline")
    parser.add_argument("--audit-views", action="store_true", help="Measure color, resolution and threshold effects")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reader_name = args.reader or ("crnn" if args.detector == "baseline" else "combined")
    if args.detector != "baseline" and reader_name != "combined":
        parser.error("Multi-view weak-box verification uses the combined reader.")
    with args.split.open() as stream:
        crop_names = {r["crop"] for r in csv.DictReader(stream)
                      if r["source"] == "witvix_v3" and r["split"] == args.partition}
    photos = defaultdict(list)
    with (args.witvix_dir / "plates.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["crop"] in crop_names:
                photos[row["image"]].append(row)
    if not photos:
        parser.error("No labeled vehicle photos matched the split.")
    with (args.witvix_dir / "metadata.csv").open() as stream:
        light = {r["image"]: r["light"] for r in csv.DictReader(stream)}
    torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = Path("models/yolov8_3e.pt")
    detector = PlateDetector(weights)
    if reader_name == "combined":
        from .plate_reader import PlateReader
        reader = PlateReader(args.checkpoint)
    else:
        reader = OCRModel(args.checkpoint)
    modes = ["baseline", "multiview"] if args.detector == "compare" else [args.detector]
    report = {}
    for mode in modes:
        report[mode] = evaluate(detector, reader, mode, photos, args.witvix_dir, light)
        print(mode, report[mode], flush=True)
    if len(modes) == 1:
        report = report[modes[0]]
    report.update(partition=args.partition, reader=reader_name, detector_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    if args.audit_views:
        report["single_view_audit"] = audit_views(detector, photos, args.witvix_dir)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
