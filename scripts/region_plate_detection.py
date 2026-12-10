"""Verify reflective regions from a traffic frame with the existing CCPD detector."""
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou, nms


def mean_in_box(integral, left, top, right, bottom):
    """Vectorized rectangle means. Integral images have an extra top row and left column."""
    height, width = np.array(integral.shape) - 1
    left, right = left.clip(0, width - 1), right.clip(1, width)
    top, bottom = top.clip(0, height - 1), bottom.clip(1, height)
    total = integral[bottom, right] + integral[top, left] - integral[top, right] - integral[bottom, left]
    return total / np.maximum(1, (right - left) * (bottom - top))


def reflective_regions(frame, mser):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pixels, rects = mser.detectRegions(gray)
    if len(rects) == 0:
        return torch.empty((0, 5), dtype=torch.float32)
    rects = np.asarray(rects).reshape(-1, 4)
    x, y, w, h = rects.T
    fill = np.array([len(p) for p in pixels]) / np.maximum(1, w * h)
    keep = ((h >= 4) & (h <= 26) & (w >= 7) & (w <= 90) &
            (w > h * 1.05) & (w < h * 4.8) & (fill > 0.56))
    x, y, w, h, fill = (v[keep] for v in (x, y, w, h, fill))
    right, bottom = x + w, y + h

    luminance = cv2.integral(gray, sdepth=cv2.CV_64F)
    center = mean_in_box(luminance, x, y, right, bottom)
    surround = (mean_in_box(luminance, x - w // 3, y, x, bottom)
                + mean_in_box(luminance, right, y, right + w // 3, bottom)
                + mean_in_box(luminance, x, y - h // 2, right, y)
                + mean_in_box(luminance, x, bottom, right, bottom + h // 2)) / 4
    contrast = center - surround
    # Text strokes and a nearby red lamp help prioritize a bounded number of crops.
    gradient = cv2.absdiff(gray[:, 1:], gray[:, :-1])
    gradient = np.pad(gradient, ((0, 0), (0, 1)))
    detail = mean_in_box(cv2.integral(gradient, sdepth=cv2.CV_64F), x + 1, y + 1, right - 1, bottom - 1)
    red = (((hsv[:, :, 0] < 13) | (hsv[:, :, 0] > 165)) & (hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 75))
    lamp = mean_in_box(cv2.integral(red.astype(np.uint8), sdepth=cv2.CV_64F),
                       x - w // 4, y - 2 * h, right + w // 4, y)
    rank = contrast.clip(0, 100) * fill ** 2 * np.clip(detail / 15, 0.2, 1) * (1 + np.clip(lamp * 4, 0, 1.5))
    saturation = mean_in_box(cv2.integral(hsv[:, :, 1], sdepth=cv2.CV_64F), x, y, right, bottom)
    keep = (contrast >= 13) & (center > 55) & (saturation < 135)
    regions = torch.from_numpy(np.stack((x, y, right, bottom, rank), axis=1)[keep].astype(np.float32))
    return regions[nms(regions[:, :4], regions[:, 4], 0.38)[:50]]


def region_confidences(frame, regions, model):
    """Pack up to 50 context crops into two 640-square inputs, then map YOLO boxes back."""
    scores = np.zeros(len(regions))
    if not len(regions):
        return scores
    height, width = frame.shape[:2]
    boards, crops = [], []
    for i, (left, top, right, bottom, _) in enumerate(regions.tolist()):
        w, h = right - left, bottom - top
        cx, cy = (right + left) / 2, (bottom + top) / 2
        x, y = max(0, round(cx - 1.5 * w)), max(0, round(cy - 3.5 * h))
        r, b = min(width, round(cx + 1.5 * w)), min(height, round(cy + 3.5 * h))
        crops.append((x, y, r, b))
        if i % 25 == 0:
            boards.append(np.full((640, 640, 3), 114, dtype=np.uint8))
        dx, dy = (i % 5) * 128, ((i % 25) // 5) * 128
        boards[-1][dy:dy+128, dx:dx+128] = cv2.resize(frame[y:b, x:r], (128, 128), interpolation=cv2.INTER_CUBIC)

    for board_index, result in enumerate(model(boards, imgsz=640, conf=0.035, verbose=False)):
        for coords, confidence in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
            left, top, right, bottom = coords
            col, row = int((left + right) / 256), int((top + bottom) / 256)
            i = 25 * board_index + 5 * row + col
            if not (0 <= col < 5 and 0 <= row < 5 and i < len(regions)):
                continue
            x, y, r, b = crops[i]
            scale = torch.tensor([(r - x) / 128, (b - y) / 128] * 2)
            source = (torch.tensor(coords) - torch.tensor([128 * col, 128 * row] * 2)) * scale
            source += torch.tensor([x, y, x, y])
            if box_iou(source[None], regions[i:i+1, :4]).item() >= 0.45:
                scores[i] = max(scores[i], confidence)
    return scores


@dataclass
class RegionTrack:
    box: np.ndarray
    frame: int
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    anchors: list = field(default_factory=list)


class RegionRecovery:
    """Associate reflective regions within one video and confirm them with repeated YOLO evidence."""

    def __init__(self):
        self.mser = cv2.MSER_create(5, 12, 1450, 0.28, 0.18)
        self.mser.setPass2Only(True)
        self.tracks = {}
        self.next_id = 1

    def detect(self, frame, detector):
        if min(frame.shape[:2]) < 8:
            return np.empty((0, 5)), np.empty(0)
        regions = reflective_regions(frame, self.mser)
        return regions.numpy(), region_confidences(frame, regions, detector.model)

    def associate(self, frame_number, regions, scores):
        track_ids = list(self.tracks)
        predicted = [t.box + (frame_number - t.frame) * t.velocity for t in self.tracks.values()]
        predicted = torch.tensor(np.asarray(predicted).reshape(-1, 4))
        overlaps = box_iou(predicted, torch.from_numpy(regions[:, :4])).numpy()
        rows, cols = linear_sum_assignment(np.where(overlaps >= 0.30, 20 + overlaps, 0), maximize=True)
        links = {col: track_ids[row] for row, col in zip(rows, cols) if overlaps[row, col] >= 0.30}
        confirmed = []
        for i, (region, score) in enumerate(zip(regions, scores)):
            box, quality = region[:4], region[4]
            if i in links:
                key = links[i]
                track = self.tracks[key]
                delta = (box - track.box) / (frame_number - track.frame)
                track.velocity = 0.5 * (delta + track.velocity)
                track.frame, track.box = frame_number, box
            else:
                key = self.next_id
                self.next_id += 1
                track = self.tracks[key] = RegionTrack(box, frame_number)
            track.anchors = [(n, s) for n, s in track.anchors if frame_number - n <= 12]
            if score >= 0.08 and quality >= 45:
                track.anchors.append((frame_number, score))
            if (quality >= 45 and box[3] - box[1] <= 23 and len(track.anchors) >= 2
                    and max(s for _, s in track.anchors) >= 0.18):
                confirmed.append((key, box, max(s for _, s in track.anchors)))
        self.tracks = {k: t for k, t in self.tracks.items() if frame_number - t.frame < 2}
        return confirmed

    def supplement(self, frame_number, regions, scores, existing_boxes):
        confirmed = self.associate(frame_number, regions, scores)
        if not confirmed or not len(existing_boxes):
            return confirmed
        proposals = torch.from_numpy(np.stack([box for _, box, _ in confirmed]))
        existing = torch.as_tensor(existing_boxes, dtype=proposals.dtype).reshape(-1, 4)
        overlaps = box_iou(proposals, existing).amax(1)
        return [item for item, overlap in zip(confirmed, overlaps) if overlap < 0.25]
