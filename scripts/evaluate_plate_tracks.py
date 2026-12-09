"""Score track IDs and end-to-end OCR on manually boxed video keyframes."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

COORDS = ("x1", "y1", "x2", "y2")


def load_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def iou(a, b):
    x, y, r, s = (float(a[k]) for k in COORDS)
    u, v, w, h = (float(b[k]) for k in COORDS)
    intersection = max(0, min(r, w) - max(x, u)) * max(0, min(s, h) - max(y, v))
    return intersection / ((r - x) * (s - y) + (w - u) * (h - v) - intersection)


def assignments(weights, threshold):
    # Maximize the number of valid pairs, then their summed weights.
    valid = weights >= threshold
    bonus = weights.sum() + 1
    rows, cols = linear_sum_assignment(np.where(valid, bonus + weights, 0), maximize=True)
    return [(i, j) for i, j in zip(rows, cols) if valid[i, j]]


def evaluate(labels, run):
    if not labels:
        raise ValueError("Provide at least one labeled box")
    settings = json.loads((run / "run.json").read_text())
    observations = load_rows(run / "observations.csv")
    results = {r["track_id"]: r for r in load_rows(run / "tracks.csv")}
    truth_by_frame = defaultdict(list)
    pred_by_frame = defaultdict(list)
    expected = {}
    for row in labels:
        frame = int(row["frame"])
        if not 0 <= frame < settings["source_frames"] or frame % settings["stride"]:
            raise ValueError(f"Frame {frame} is outside the processed frames")
        if row["track_id"] in expected and expected[row["track_id"]] != row["text_sha256"]:
            raise ValueError(f"Inconsistent transcription for track {row['track_id']}")
        truth_by_frame[frame].append(row)
        expected[row["track_id"]] = row["text_sha256"]
    for row in observations:
        pred_by_frame[int(row["frame"])].append(row)
    pair_counts = Counter()
    previous = {}
    unmatched_predictions = 0
    switches = 0
    for frame, refs in sorted(truth_by_frame.items()):
        preds = pred_by_frame[frame]
        if not preds:
            continue
        overlaps = np.array([[iou(a, b) for b in preds] for a in refs])
        pairs = assignments(overlaps, 0.5)
        unmatched_predictions += len(preds) - len(pairs)
        for i, j in pairs:
            ref, pred = refs[i]["track_id"], preds[j]["track_id"]
            pair_counts[ref, pred] += 1
            if ref in previous and previous[ref] != pred:
                switches += 1
            previous[ref] = pred
    truth_ids, pred_ids = list(expected), list(results)
    counts = np.array([[pair_counts[t, p] for p in pred_ids] for t in truth_ids])
    metrics = dict(labeled_tracks=len(truth_ids), labeled_boxes=len(labels),
                   matched_boxes=sum(pair_counts.values()), missed_tracks=len(truth_ids) - len(previous),
                   observed_id_switches=switches, readable_tracks=sum(bool(v) for v in expected.values()),
                   first_read_exact=0, voted_text_exact=0,
                   unmatched_predictions_on_labeled_frames=unmatched_predictions,
                   predicted_ids_without_labeled_match=len(results) - len({p for _, p in pair_counts}),
                   matched_boxes_by_reference={ref: sum(pair_counts[ref, p] for p in pred_ids)
                                               for ref in truth_ids})
    for i, j in assignments(counts, 1):
        ref, pred = truth_ids[i], pred_ids[j]
        for field in ("first_read", "voted_text"):
            digest = hashlib.sha256(results[pred][field].encode("ascii")).hexdigest()
            metrics[field + "_exact"] += int(digest == expected[ref])
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(load_rows(args.labels), args.run), indent=2))
