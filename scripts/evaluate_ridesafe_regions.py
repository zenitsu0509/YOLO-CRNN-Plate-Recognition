"""Paired evaluation of a frozen region-zoom supplement and the tiled RideSafe tracker."""
import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou

from .evaluate_plate_tracks import COORDS, assignments, load_rows
from .evaluate_ridesafe_windows import HELD_OUT, WINDOW, reference_frames, score, write_window
from .plate_detection import PlateDetector
from .plate_reader import PlateReader
from .region_plate_detection import RegionRecovery
from .tiled_plate_detection import TiledPlateRecovery, plausible_patch, tile_boxes
from .track_plates import YellowPlateHistory, track_video

FRESH = ("20211111162135_0060", "20220809140229_0060", "20220809151403_0060")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def additional_observations(baseline, recovery, features):
    existing = defaultdict(list)
    for row in baseline:
        existing[int(row["frame"])].append([float(row[k]) for k in COORDS])
    extra = []
    count = 0
    for n, (regions, scores) in enumerate(features):
        count += 1
        for key, box, confidence in recovery.supplement(n, regions, scores, existing[n]):
            extra.append(dict(frame=n, track_id=f"R{key}", **dict(zip(COORDS, map(round, box.tolist()))),
                              decision="region", confidence=confidence, text=""))
    if count != WINDOW:
        raise ValueError(f"Expected {WINDOW} frames of candidate features, got {count}")
    return extra


def scored(frames, rows, start):
    metrics = score(frames, rows, start)
    metrics["unmatched_outputs"] = metrics["tracker_boxes_on_annotated_frames"] - metrics["matched_boxes"]
    return metrics


def paired_report(frames, baseline, extra, start):
    return dict(tiled=scored(frames, baseline, start), tiled_plus_regions=scored(frames, baseline + extra, start))


def totals(reports):
    return {mode: {key: sum(item[mode][key] for item in reports.values())
                   for key in next(iter(reports.values()))[mode]} for mode in ("tiled", "tiled_plus_regions")}


def window_frames(video):
    cap = cv2.VideoCapture(str(video))
    try:
        for number in range(WINDOW):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing window frame {number} in {video}")
            yield frame
    finally:
        cap.release()


def small_matches(truth, boxes, threshold=0.5):
    small = truth[:, 3] - truth[:, 1] < 20
    pairs = assignments(box_iou(truth, boxes).numpy(), threshold)
    return sum(int(small[i]) for i, _ in pairs)


def reference_tensor(refs):
    return torch.tensor([[float(r[k]) for k in COORDS] for r in refs], dtype=torch.float32).reshape(-1, 4)


def candidate_features(window, recovery, detector, frames, start, audit_counts):
    for n, image in enumerate(window_frames(window), start=start):
        regions, scores = recovery.detect(image, detector)
        if audit_counts is not None and n in frames:
            truth = reference_tensor(frames[n])
            for key, threshold in (("top_50_regions", 0), ("yolo_agrees_at_0035", 0.035),
                                   ("yolo_agrees_at_008", 0.08), ("yolo_agrees_at_018", 0.18)):
                boxes = torch.from_numpy(regions[scores >= threshold, :4])
                audit_counts[key] += small_matches(truth, boxes)
        yield regions, scores


def audit_frame(detector, reader, image, refs):
    truth = reference_tensor(refs)
    small = truth[:, 3] - truth[:, 1] < 20
    base = detector.read(image, reader, "small-yellow")
    base_boxes = torch.tensor([d.bbox for d in base]).reshape(-1, 4)
    accepted = torch.tensor([d.bbox for d in base if d.decision != "rejected"]).reshape(-1, 4)
    tiles = tile_boxes(detector, image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    keep = [i for i, b in enumerate(tiles) if plausible_patch(gray, sat, b[:4].round().int().tolist())]
    union = torch.cat((tiles[:, :4], base_boxes))
    stages = (("base_only", base_boxes, 0.5), ("tile_only", tiles[:, :4], 0.5),
              ("all_proposals", union, 0.5), ("loose_overlap", union, 0.1), ("union_iou25", union, 0.25),
              ("appearance_plus_base", torch.cat((tiles[keep, :4], accepted)), 0.5))
    counts = dict(refs=len(truth), small=int(small.sum()))
    for label, boxes, threshold in stages:
        counts[label] = small_matches(truth, boxes, threshold)
    return counts


def temporal_matches(detector, reader, previous, current, refs):
    # Both pre-ByteTrack confirmation gates use the immediately preceding frame.
    tiles, yellow = TiledPlateRecovery(), YellowPlateHistory()
    for image in (previous, current):
        if image is None:
            continue
        proposals = detector.read(image, reader, "small-yellow")
        yellow.confirm(image, proposals)
        eligible = tiles.read(image, detector, reader, proposals)
    boxes = torch.tensor([d.bbox for d in eligible if d.decision != "rejected"]).reshape(-1, 4)
    return small_matches(reference_tensor(refs), boxes)


def benchmark(name, videos, annotations, detector, reader, audit=False):
    source, xml = videos / (name + ".mp4"), annotations / (name + ".xml")
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        window = temp / "window.mkv"
        start, width, height, digest = write_window(source, window)
        baseline_run = temp / "tiled"
        run = track_video(window, baseline_run, 1, detector, reader, mode="tiled")
        if run["processed_frames"] != WINDOW:
            raise ValueError(f"Incomplete tracker run for {name}")
        baseline = load_rows(baseline_run / "observations.csv")
        recovery = RegionRecovery()
        frames = reference_frames(xml, start, width, height)
        region_counts = defaultdict(int) if audit else None
        features = candidate_features(window, recovery, detector, frames, start, region_counts)
        extra = additional_observations(baseline, recovery, features)
        report = paired_report(frames, baseline, extra, start)
        if audit:
            counts = defaultdict(int)
            previous = None
            for n, im in enumerate(window_frames(window), start=start):
                if n in frames:
                    stage = audit_frame(detector, reader, im, frames[n])
                    stage["temporally_accepted_before_bytetrack"] = (
                        temporal_matches(detector, reader, previous, im, frames[n]) if stage["all_proposals"] else 0
                    )
                    for key, value in stage.items():
                        counts[key] += value
                previous = im
            report["proposal_audit"] = dict(counts)
            report["region_audit"] = dict(region_counts)
    return dict(first_source_frame=start, processed_frames=WINDOW, decoded_window_sha256=digest,
                annotation_sha256=sha256(xml), source_sha256=sha256(source), **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "fresh"), default="fresh")
    parser.add_argument("--audit-proposals", action="store_true", help="Trace tiled proposals on labeled frames")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    detector = PlateDetector()
    reader = PlateReader("models/best_plate_ocr_model.pth")
    clips = {}
    for name in HELD_OUT if args.cohort == "development" else FRESH:
        clips[name] = benchmark(name, args.videos, args.annotations, detector, reader, args.audit_proposals)
        print(name, clips[name]["tiled_plus_regions"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(cohort=args.cohort, clips=clips, totals=totals(clips)), indent=2) + "\n")


if __name__ == "__main__":
    main()
