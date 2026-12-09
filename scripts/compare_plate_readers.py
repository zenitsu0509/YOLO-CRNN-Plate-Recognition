"""Fit the reading selector on training IDs or evaluate frozen readers on the saved split."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from .ocr_metrics import edit_distance
from .plate_reader import PlateReader
from .reader_selection import candidate_features, select_reading


def run_inference(reader, path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable plate crop: {path}")
    return reader.readings(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def fit(reader, samples, output):
    features, correct = [], []
    for path, truth, _ in samples:
        for prediction, vector in candidate_features(run_inference(reader, path)):
            features.append(vector)
            correct.append(int(prediction == truth))
    x, y = np.stack(features), np.asarray(correct)
    def objective(weights):
        logits = np.einsum("ij,j->i", x, weights)
        penalty = weights.copy()
        penalty[0] = 0
        loss = (np.logaddexp(0, logits) - y * logits).sum() + np.dot(penalty, penalty) / 2
        gradient = np.einsum("ij,i->j", x, expit(logits) - y) + penalty
        return loss, gradient
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 300})
    if not result.success:
        raise RuntimeError(result.message)
    output.write_text(json.dumps({"weights": result.x.tolist()}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-csv", type=Path, required=True)
    parser.add_argument("--local-images", type=Path, required=True)
    parser.add_argument("--witvix-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_plate_ocr_model.pth"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fit-weights", type=Path)
    action.add_argument("--report", type=Path)
    args = parser.parse_args()
    with args.local_csv.open(encoding="utf-8-sig", newline="") as stream:
        local = [(args.local_images / row["merged_filename"], row["plate_text"], "unknown")
                 for row in csv.DictReader(stream)]
    with args.split.open(newline="") as stream:
        split = {r["crop"]: r["split"] for r in csv.DictReader(stream) if r["source"] == "witvix_v3"}
    parts = defaultdict(list)
    with (args.witvix_dir / "plates.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["crop"] in split:
                parts[split[row["crop"]]].append(
                    (args.witvix_dir / "plates" / row["crop"], row["plate_text"], row["layout"]))

    torch.set_num_threads(min(3, torch.get_num_threads()))
    reader = PlateReader(args.checkpoint)
    if args.fit_weights:
        random.Random(42).shuffle(local)
        fit(reader, parts["train"] + local[:160], args.fit_weights)
        return
    report = {}
    for name, samples in [("validation", parts["validation"]), ("test", parts["test"]),
                          ("original_corpus", local)]:
        totals = defaultdict(lambda: defaultdict(lambda: dict(n=0, exact=0, edits=0, chars=0)))
        for path, truth, layout in samples:
            readings = run_inference(reader, path)
            predictions = {k: readings[k][0] for k in ("crnn", "cct", "line")}
            predictions["combined"] = select_reading(readings, reader.weights)
            for model, pred in predictions.items():
                for cohort in ("all", layout):
                    tally = totals[cohort][model]
                    tally["n"] += 1
                    tally["exact"] += pred == truth
                    tally["edits"] += edit_distance(pred, truth)
                    tally["chars"] += len(truth)
        for group in totals.values():
            for tally in group.values():
                tally["cer"] = tally["edits"] / tally["chars"]
        report[name] = totals
        print(name, totals["all"]["combined"], flush=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
