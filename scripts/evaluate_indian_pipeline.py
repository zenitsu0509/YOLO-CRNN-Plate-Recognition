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
from .ocr_metrics import edit_distance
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


def evaluate_crops(reader, photos, root):
    total = exact = edits = characters = 0
    for rows in photos.values():
        for row in rows:
            path = root / "plates" / row["crop"]
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot decode labeled crop {path}")
            prediction = reader.predict(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            reference = row["plate_text"]
            total += 1
            exact += prediction == reference
            edits += edit_distance(prediction, reference)
            characters += len(reference)
    return dict(crops=total, exact=exact, edits=edits, reference_characters=characters,
                cer=edits / characters)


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
    parser.add_argument("--split", type=Path, help="Experiment split.csv. Test evaluation defaults to the bundled crop list.")
    parser.add_argument("--partition", choices=["validation", "test"], default="test")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_plate_ocr_model.pth"))
    parser.add_argument("--reader", choices=["crnn", "combined"])
    parser.add_argument("--detector", choices=["baseline", "multiview", "small-yellow", "compare"], default="baseline",
                        help="small-yellow evaluates its single-frame detector on independent photos")
    parser.add_argument("--score-crops", action="store_true", help="Score the reader on the supplied crops as well")
    parser.add_argument("--audit-views", action="store_true", help="Measure color, resolution and threshold effects")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reader_name = args.reader or ("crnn" if args.detector == "baseline" else "combined")
    if args.detector != "baseline" and reader_name != "combined":
        parser.error("Multi-view weak-box verification uses the combined reader.")
    split_path = args.split or Path(__file__).resolve().parents[1] / "evaluation" / "witvix-v3-test.txt"
    if args.split:
        with split_path.open(newline="") as stream:
            crop_ids = [r["crop"] for r in csv.DictReader(stream)
                        if r["source"] == "witvix_v3" and r["split"] == args.partition]
    elif args.partition == "test":
        crop_ids = split_path.read_text().splitlines()
    else:
        parser.error("Pass the experiment --split for validation.")
    crop_names = set(crop_ids)
    if not crop_names or len(crop_names) != len(crop_ids):
        parser.error("The selected partition must contain unique crop IDs.")
    photos = defaultdict(list)
    with (args.witvix_dir / "plates.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = {r["image"] for r in rows if r["crop"] in crop_names}
    for row in rows:
        if row["image"] in selected:
            photos[row["image"]].append(row)
    actual = [row["crop"] for group in photos.values() for row in group]
    if len(actual) != len(crop_ids) or set(actual) != crop_names:
        parser.error("The selected crop IDs must exactly match all annotations of the selected photos.")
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
    report.update(partition=args.partition, reader=reader_name, detector_mode=args.detector,
                  split_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest(),
                  crop_ids_sha256=hashlib.sha256(("\n".join(sorted(crop_ids)) + "\n").encode()).hexdigest(),
                  detector_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())
    if args.score_crops:
        report["crop_ocr"] = evaluate_crops(reader, photos, args.witvix_dir)
    if args.audit_views:
        report["single_view_audit"] = audit_views(detector, photos, args.witvix_dir)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
