"""Localize plates with one CCPD checkpoint and read the original-color pixels."""
from dataclasses import dataclass

import cv2
import torch
from torchvision.ops import box_iou, nms
from ultralytics import YOLO

from .reader_selection import COMMON_FORMAT, select_reading


@dataclass
class PlateResult:
    bbox: tuple
    confidence: float
    text: str
    decision: str


def yellow_background(image, bbox):
    height, width = image.shape[:2]
    x, y, right, bottom = (round(float(v)) for v in bbox)
    crop = image[max(0, y):min(height, bottom), max(0, x):min(width, right)]
    if not crop.size:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (8, 35, 55), (42, 255, 255))
    return cv2.countNonZero(yellow) >= 0.45 * yellow.size


class PlateDetector:
    def __init__(self, checkpoint="models/yolov8_3e.pt"):
        self.model = YOLO(checkpoint)

    def single_view(self, image, size=640, confidence=0.5):
        boxes = self.model(image, imgsz=size, conf=confidence, verbose=False)[0].boxes
        return torch.cat((boxes.xyxy, boxes.conf[:, None]), dim=1).cpu()

    def candidates(self, image, *, small_yellow=False):
        height, width = image.shape[:2]
        short_height = max(1, round(height / 1.4))
        wide = cv2.resize(image, (width, short_height), interpolation=cv2.INTER_AREA)
        native = self.single_view(image, 640, 0.10)
        inverted_image = cv2.bitwise_not(image)
        inverted = self.single_view(inverted_image, 640, 0.015)
        stretched = self.single_view(cv2.bitwise_not(wide), 800, 0.015)
        stretched[:, [1, 3]] *= height / short_height
        views = [native, inverted, stretched]
        if small_yellow:
            # Test both orientations for short lines of dark characters. OCR still sees the original.
            for scale, size, mirror in ((1.5, 960, False), (2.0, 800, True)):
                tall = cv2.resize(inverted_image, (width, round(height * scale)))
                if mirror:
                    tall = cv2.flip(tall, 1)
                extra = self.single_view(tall, size, 0.02)
                if mirror:
                    extra[:, [0, 2]] = width - extra[:, [2, 0]]
                extra[:, [1, 3]] *= height / tall.shape[0]
                indices = [i for i, box in enumerate(extra) if yellow_background(image, box[:4])]
                views.append(extra[indices])
        boxes = torch.cat(views)
        keep = nms(boxes[:, :4], boxes[:, 4], 0.45)
        if not len(keep):
            return []
        overlap = box_iou(boxes[keep, :4], boxes[:, :4])
        results = []
        for index, ious in zip(keep, overlap):
            peers = boxes[ious >= 0.55]
            coords = (peers[:, :4] * peers[:, 4:5]).sum(0) / peers[:, 4].sum()
            # Each view gets one vote even if it returned several nearby boxes.
            matching = box_iou(coords[None], boxes[:, :4])[0] >= 0.55
            votes = 0
            for view, mask in zip(views, matching.split([len(v) for v in views])):
                if torch.any(view[mask, 4] >= 0.35):
                    votes += 1
            score = float(boxes[index, 4])
            results.append((coords.tolist(), score, score >= 0.70 or votes >= 2))
        return results

    def read(self, image, reader, mode="multiview"):
        if mode == "baseline":
            candidates = [(b[:4].tolist(), float(b[4]), True) for b in self.single_view(image)]
        elif mode in ("multiview", "small-yellow"):
            candidates = self.candidates(image, small_yellow=mode == "small-yellow")
        else:
            raise ValueError(f"Unknown detector mode: {mode}")
        height, width = image.shape[:2]
        results = []
        for coords, score, visual in candidates:
            x, y, right, bottom = map(int, coords)
            if mode == "baseline":
                dx = dy = 5
            else:
                dx = max(1, round(0.05 * (right - x)))
                dy = max(1, round(0.05 * (bottom - y)))
            crop = image[max(0, y-dy):min(height, bottom+dy), max(0, x-dx):min(width, right+dx)]
            if not crop.size:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            decision = "yolo" if visual else "rejected"
            if visual:
                text = reader.predict(rgb)
            else:
                readings = reader.readings(rgb)
                text = select_reading(readings, reader.weights)
                support = {source: conf for source, (t, conf) in readings.items() if text and t == text}
                families = {s if s in ("crnn", "cct") else "paddle" for s in support}
                transfer_score = max((v for s, v in support.items() if s != "crnn"), default=0)
                if transfer_score >= 0.88 and (COMMON_FORMAT.fullmatch(text) or len(families) >= 2):
                    decision = "ocr"
            # A high box score or reader agreement can also occur on painted words.
            if mode != "baseline" and text and not any(c.isdigit() for c in text):
                decision = "rejected"
            results.append(PlateResult(tuple(coords), score, text, decision))
        return results


def annotate(image, results, text_color):
    annotated = image.copy()
    for result in results:
        if result.decision == "rejected":
            continue
        x, y, right, bottom = map(int, result.bbox)
        cv2.rectangle(annotated, (x, y), (right, bottom), (0, 255, 0), 3)
        label_y = y - 15 if y > 30 else y + 25
        cv2.putText(annotated, result.text, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 3)
    return annotated
