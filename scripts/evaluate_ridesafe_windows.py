"""Score the fixed RideSafe-400 video windows against publisher-provided plate boxes."""
import argparse
import hashlib
import json
import re
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .evaluate_plate_tracks import assignments, iou, load_rows
from .plate_detection import PlateDetector
from .plate_reader import PlateReader
from .reader_selection import COMMON_FORMAT
from .track_plates import track_video

# Sorted video indices 0, 24 and 49 of the 50 files in videoset1_videos_part1.zip.
CLIPS = ("20211109123408_0060", "20211109155657_0060", "20211125115351_0060")
# Filename-only selection from videoset2, with ten minutes between capture times.
HELD_OUT = ("20211125085940_0060", "20211125120945_0060", "20211125132906_0060")
WINDOW = 120


def reference_frames(xml_path, start, width, height):
    root = ET.parse(xml_path).getroot()
    size = root.find(".//original_size")
    if (int(size.findtext("width")), int(size.findtext("height"))) != (width, height):
        raise ValueError("Source video dimensions must match the annotation coordinate system")
    first = int(root.findtext(".//start_frame"))
    last = int(root.findtext(".//stop_frame"))
    step = int(re.fullmatch(r"step=(\d+)", root.findtext(".//frame_filter")).group(1))
    # Include the empty annotated frames when counting tracker output.
    frames = {f: [] for f in range(first, last + 1, step) if start <= f < start + WINDOW}
    for track in root.findall("track"):
        if track.get("label") != "license_plate":
            continue
        for box in track.findall("box"):
            frame = int(box.get("frame"))
            if frame not in frames or box.get("outside") == "1":
                continue
            text = box.findtext("attribute[@name='lp_number']", "").upper()
            normalized = re.sub(r"[\s-]+", "", text)
            frames[frame].append(dict(x1=box.get("xtl"), y1=box.get("ytl"),
                                      x2=box.get("xbr"), y2=box.get("ybr"),
                                      text=normalized if COMMON_FORMAT.fullmatch(normalized) else ""))
    return frames


def write_window(source, output):
    cap = cv2.VideoCapture(str(source))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        start = (total - WINDOW) // 2
        if start < 0 or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise ValueError(f"Cannot read benchmark window from {source}")
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"FFV1"),
                                 cap.get(cv2.CAP_PROP_FPS), (width, height))
        if not writer.isOpened():
            raise RuntimeError("A lossless FFV1 video writer is required")
        digest = hashlib.sha256()
        try:
            for _ in range(WINDOW):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Incomplete source window")
                digest.update(frame)
                writer.write(frame)
        finally:
            writer.release()
    finally:
        cap.release()
    # Check the exact pixels that the ordinary video pipeline will see.
    check = cv2.VideoCapture(str(output))
    actual = hashlib.sha256()
    try:
        for _ in range(WINDOW):
            ok, frame = check.read()
            if not ok:
                raise ValueError("Incomplete extracted window")
            actual.update(frame)
    finally:
        check.release()
    if digest.digest() != actual.digest():
        raise ValueError("Extraction altered the decoded source pixels")
    return start, width, height, actual.hexdigest()


def score(frames, observations, start):
    by_frame = defaultdict(list)
    for row in observations:
        by_frame[start + int(row["frame"])].append(row)
    matched = outputs = readable = exact = 0
    small_refs = small_matches = 0
    for frame, refs in frames.items():
        preds = by_frame[frame]
        outputs += len(preds)
        readable += sum(bool(r["text"]) for r in refs)
        small = [float(r["y2"]) - float(r["y1"]) < 20 for r in refs]
        small_refs += sum(small)
        if preds and refs:
            overlaps = np.array([[iou(r, p) for p in preds] for r in refs])
            for i, j in assignments(overlaps, 0.5):
                matched += 1
                small_matches += int(small[i])
                exact += int(bool(refs[i]["text"]) and refs[i]["text"] == preds[j]["text"])
    return dict(annotated_frames=len(frames), reference_boxes=sum(map(len, frames.values())),
                matched_boxes=matched, tracker_boxes_on_annotated_frames=outputs,
                readable_reference_boxes=readable, matched_and_read_exactly=exact,
                reference_boxes_under_20px=small_refs, matched_boxes_under_20px=small_matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=["original", "held-out"], default="original")
    parser.add_argument("--detector", choices=["small-yellow", "tiled"], default="small-yellow")
    args = parser.parse_args()
    detector = PlateDetector()
    reader = PlateReader("models/best_plate_ocr_model.pth")
    reports = {}
    names = HELD_OUT if args.cohort == "held-out" else CLIPS
    for name in names:
        video = args.videos / (name + ".mp4")
        xml = args.annotations / (name + ".xml")
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            window = temp / "window.mkv"
            start, width, height, digest = write_window(video, window)
            frames = reference_frames(xml, start, width, height)
            run = temp / "tracking"
            settings = track_video(window, run, 1, detector, reader, mode=args.detector)
            if settings["processed_frames"] != WINDOW:
                raise ValueError("Tracking stopped before the end of the window")
            metrics = score(frames, load_rows(run / "observations.csv"), start)
            reports[name] = dict(first_source_frame=start, processed_frames=WINDOW,
                                 decoded_window_sha256=digest, annotation_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),
                                 elapsed_seconds=settings["elapsed_seconds"], **metrics)
            print(name, metrics, flush=True)
    totals = {key: sum(report[key] for report in reports.values()) for key in metrics}
    totals["box_recall"] = totals["matched_boxes"] / totals["reference_boxes"] if totals["reference_boxes"] else None
    args.output.write_text(json.dumps(dict(mode=args.detector, cohort=args.cohort, stride=1, iou=0.5, clips=reports,
                                          totals=totals), indent=2) + "\n")


if __name__ == "__main__":
    main()
