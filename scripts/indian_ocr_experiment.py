"""Evaluate the Indian CRNN on plate crops and optionally fine-tune a candidate."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import torch

from .indian_ocr import OCRModel, decode_predictions
from .ocr_metrics import edit_distance


def read_crops(table, images, filename_column, group_by_image=False):
    samples = []
    scene_labels = {}
    with table.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            label = row["plate_text"].strip().upper()
            path = images / row[filename_column]
            if not path.is_file() or not label.isascii() or not label.isalnum():
                raise ValueError(f"Invalid crop or transcription at {path}")
            if group_by_image and scene_labels.setdefault(row["image"], label) != label:
                raise ValueError("Multiple identities share a photo. Group that scene before splitting.")
            samples.append((path, label))
    if not samples:
        raise ValueError(f"No OCR crops in {table}")
    return samples


def partition(local, external, seed):
    local_ids = {text for _, text in local}
    external_ids = sorted({text for _, text in external} - local_ids)
    if len(external_ids) < 10:
        raise ValueError("Too few independent external identities for a three-way split.")
    random.Random(seed).shuffle(external_ids)
    n = round(len(external_ids) * 0.15)
    test = set(external_ids[:n])
    validation = set(external_ids[n:2*n])
    parts = {"train": [], "validation": [], "test": []}
    for sample in external:
        text = sample[1]
        if text in local_ids:
            continue
        split = "test" if text in test else "validation" if text in validation else "train"
        parts[split].append(sample)
    return parts


def batches(samples, reader, size):
    for start in range(0, len(samples), size):
        tensors, labels = [], []
        for path, label in samples[start:start+size]:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable image: {path}")
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensors.append(reader.transform(image=rgb)["image"])
            labels.append(label)
        yield torch.stack(tensors).to(reader.device), labels


@torch.inference_mode()
def evaluate(samples, reader, size):
    reader.model.eval()
    exact = errors = characters = 0
    for images, labels in batches(samples, reader, size):
        predictions = decode_predictions(reader.model(images), reader.idx_map)
        for prediction, truth in zip(predictions, labels, strict=True):
            exact += prediction == truth
            errors += edit_distance(prediction, truth)
            characters += len(truth)
    return {"crops": len(samples), "correct": exact, "exact_match": exact / len(samples),
            "cer": errors / characters, "edit_errors": errors, "characters": characters}


def train_epoch(samples, reader, optimizer, batch_size):
    reader.model.train()
    loss_function = torch.nn.CTCLoss(blank=0)
    for images, labels in batches(samples, reader, batch_size):
        lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
        targets = torch.tensor([reader.char_map[ch] for label in labels for ch in label],
                               dtype=torch.long, device=reader.device)
        optimizer.zero_grad()
        output = reader.model(images)
        timesteps = torch.full_like(lengths, output.size(0))
        loss = loss_function(output, targets, timesteps, lengths)
        if not torch.isfinite(loss):
            raise RuntimeError("CTC loss is non-finite. Check target lengths and labels.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.model.parameters(), 5.0)
        optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-csv", type=Path, required=True)
    parser.add_argument("--local-images", type=Path, required=True)
    parser.add_argument("--witvix-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_plate_ocr_model.pth"))
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 0 or args.batch_size < 1:
        parser.error("Epochs must be nonnegative and batch size positive.")
    local = read_crops(args.local_csv, args.local_images, "merged_filename")
    external = read_crops(args.witvix_dir / "plates.csv", args.witvix_dir / "plates", "crop", True)
    parts = partition(local, external, args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "split.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "crop", "plate_text", "split"])
        for path, label in local:
            writer.writerow(["local", path.name, label, "training_pool"])
        for split, samples in parts.items():
            for path, label in samples:
                writer.writerow(["witvix_v3", path.name, label, split])

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    reader = OCRModel(args.checkpoint)
    def measure(samples):
        return evaluate(samples, reader, args.batch_size)

    history = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "seed": args.seed, "batch_size": args.batch_size, "epochs": args.epochs,
        "external_split": {k: {"crops": len(v), "identities": len({t for _, t in v})}
                           for k, v in parts.items()},
        "local_diagnostic": measure(local),
        "baseline_validation": measure(parts["validation"]), "epochs_run": [],
    }
    def log():
        (args.output / "metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    log()
    print("Baseline:", history["local_diagnostic"], history["baseline_validation"], flush=True)
    best = history["baseline_validation"]
    best_path = args.output / "candidate.pth"
    optimizer = torch.optim.AdamW(reader.model.parameters(), lr=1e-4)
    # Sample identities uniformly so frequent frames of the same plate cannot dominate replay.
    by_label = defaultdict(list)
    for sample in local:
        by_label[sample[1]].append(sample)
    for epoch in range(1, args.epochs + 1):
        ids = rng.sample(sorted(by_label), min(len(by_label), len(parts["train"])))
        training = parts["train"] + [rng.choice(by_label[t]) for t in ids]
        rng.shuffle(training)
        train_epoch(training, reader, optimizer, args.batch_size)
        val = measure(parts["validation"])
        history["epochs_run"].append({"epoch": epoch, "training_crops": len(training), **val})
        if (val["correct"], -val["cer"]) > (best["correct"], -best["cer"]):
            best = val
            history["selected_epoch"] = epoch
            pending = best_path.with_suffix(".tmp")
            torch.save({"model_state_dict": reader.model.state_dict(), "config": reader.config,
                        "char_map": reader.char_map, "idx_map": reader.idx_map,
                        "val_accuracy": val["exact_match"], "epoch": epoch}, pending)
            pending.replace(best_path)
        log()
        print(f"Epoch {epoch}: {val}", flush=True)

    baseline = OCRModel(args.checkpoint)
    history["baseline_test"] = evaluate(parts["test"], baseline, args.batch_size)
    if best_path.exists():
        selected = OCRModel(best_path)
        history["candidate_test"] = evaluate(parts["test"], selected, args.batch_size)
        history["candidate_local_diagnostic"] = evaluate(local, selected, args.batch_size)
    log()
    print("Test:", history["baseline_test"], history.get("candidate_test"), flush=True)


if __name__ == "__main__":
    main()
