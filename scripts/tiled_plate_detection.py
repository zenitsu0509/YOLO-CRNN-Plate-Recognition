"""Experimental supplementary CCPD inference for distant, light-colored plates."""
import cv2
import numpy as np
import torch
from torchvision.ops import box_iou, nms

from .plate_detection import PlateResult
from .reader_selection import COMMON_FORMAT


def neutral_plate_view(image):
    """Map bright neutral surfaces toward CCPD blue and local dark strokes toward white."""
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    luminance = cv2.createCLAHE(3.0, (24, 14)).apply(gray)
    neutral = np.clip((95.0 - saturation) / 65.0, 0, 1)
    bright = np.clip((luminance.astype(np.float32) - 90) / 65, 0, 1)
    mask = cv2.dilate((neutral * bright * 255).astype(np.uint8), np.ones((3, 3), np.uint8))
    weight = mask[:, :, None].astype(np.float32) / 255
    strokes = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 15), np.uint8))
    ink = np.clip(strokes.astype(np.float32) * 3.5, 0, 255)
    blue = np.stack([np.maximum(ink, floor) for floor in (165, 58, 32)], axis=2)
    return (image * (1 - weight) + blue * weight).astype(np.uint8)


def tile_boxes(detector, frame):
    height, width = frame.shape[:2]
    cols = min(6, max(1, round(width / 420)))
    rows = min(4, max(1, round(height / 360)))
    tile_w = min(width, round(width * 1.18 / cols))
    tile_h = min(height, round(height * 1.18 / rows))
    view = neutral_plate_view(frame)
    xs = np.linspace(0, width - tile_w, cols).round().astype(int)
    ys = np.linspace(0, height - tile_h, rows).round().astype(int)
    origins = [(int(x), int(y)) for y in ys for x in xs]
    boxes = []
    for offset in range(0, len(origins), 6):
        batch = origins[offset:offset + 6]
        images = [view[y:y + tile_h, x:x + tile_w] for x, y in batch]
        outputs = detector.model(images, imgsz=640, conf=0.05, verbose=False)
        for (x, y), output in zip(batch, outputs):
            local = output.boxes
            source = local.xyxy.cpu() + torch.tensor([x, y, x, y])
            boxes.append(torch.cat((source, local.conf.cpu()[:, None]), dim=1))
    boxes = torch.cat(boxes)
    return boxes[nms(boxes[:, :4], boxes[:, 4], 0.45)]


def plausible_patch(gray, saturation, coords):
    x, y, right, bottom = coords
    w, h = right - x, bottom - y
    if h < 3 or not 0.75 <= w / h <= 5.5 or h * 640 / gray.shape[1] > 24:
        return False
    patch = gray[y:bottom, x:right]
    pad = max(2, round(h / 2))
    surround = gray[max(0, y-pad):bottom+pad, max(0, x-pad):right+pad]
    area = surround.size - patch.size
    if not area:
        return False
    background = (surround.sum(dtype=float) - patch.sum(dtype=float)) / area
    return patch.mean() >= background + 5 and (saturation[y:bottom, x:right] < 100).mean() >= 0.5


class TiledPlateRecovery:
    """Keep an independent tile history for each video and return supplemental boxes."""

    def __init__(self):
        self.previous = torch.empty((0, 4))

    def read(self, frame, detector, reader, existing):
        proposals = tile_boxes(detector, frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        saturation = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
        keep = [i for i, p in enumerate(proposals)
                if plausible_patch(gray, saturation, p[:4].round().int().tolist())]
        boxes = proposals[keep]
        previous = self.previous
        self.previous = boxes[:, :4]
        if not len(boxes):
            return existing
        supported = boxes[:, 4] >= 0.50
        if len(previous):
            supported |= box_iou(boxes[:, :4], previous).amax(1) >= 0.35
        accepted = [d.bbox for d in existing if d.decision != "rejected"]
        if accepted:
            supported &= box_iou(boxes[:, :4], torch.tensor(accepted)).amax(1) < 0.45
        extra = []
        for box in boxes[supported]:
            x, y, right, bottom = box[:4].round().int().tolist()
            text = ""
            if bottom - y >= 12:
                rgb = cv2.cvtColor(frame[y:bottom, x:right], cv2.COLOR_BGR2RGB)
                reading = reader.predict(rgb)
                if COMMON_FORMAT.fullmatch(reading):
                    text = reading
            extra.append(PlateResult(tuple(box[:4].tolist()), float(box[4]), text, "tile"))
        if not extra:
            return existing
        # A promoted tile replaces any overlapping weak bridge before ByteTrack association.
        retained = []
        added = torch.tensor([d.bbox for d in extra])
        for detection in existing:
            if detection.decision != "rejected" or box_iou(torch.tensor([detection.bbox]), added).max() < 0.45:
                retained.append(detection)
        return retained + extra
