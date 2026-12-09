"""Indian plate OCR with a plate transformer and line recognition for stacked text."""
import hashlib
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from torch.hub import download_url_to_file

from .indian_ocr import OCRModel
from .reader_selection import select_reading

_PADDLE = ("https://huggingface.co/monkt/paddleocr-onnx/resolve/"
           "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65/languages/english/")
_CCT = "https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/"
_ASSETS = {
    "rec.onnx": (_PADDLE, "4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7"),
    "dict.txt": (_PADDLE, "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6"),
    "cct_s_v2_global.onnx": (_CCT, "384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b"),
}
_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"


def model_asset(directory, name):
    path = directory / name
    base, digest = _ASSETS[name]
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        download_url_to_file(base + name, str(path), hash_prefix=digest)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected model checksum: {path}")
    return path


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class PlateReader:
    def __init__(self, model_path=None, *, assets=None):
        directory = Path(assets) if assets else Path(__file__).resolve().parents[1] / "models" / "plate-ocr"
        self.cct = session(model_asset(directory, "cct_s_v2_global.onnx"))
        self.lines = session(model_asset(directory, "rec.onnx"))
        self.characters = [""] + model_asset(directory, "dict.txt").read_text(encoding="utf-8").splitlines() + [" "]
        self.indian = OCRModel(model_path)
        selector = Path(__file__).with_name("reader_weights.json")
        self.weights = np.asarray(json.loads(selector.read_text())["weights"])

    def _plate(self, rgb):
        pixels = cv2.resize(rgb, (128, 64))[None]
        scores = self.cct.run(["plate"], {"input": pixels})[0][0]
        text = "".join(_ALPHABET[i] for i in scores.argmax(axis=1)).replace("_", "")
        confidence = float(np.exp(np.log(scores.max(axis=1).clip(1e-9, 1)).mean()))
        return text, confidence

    def _line(self, rgb):
        height, width = rgb.shape[:2]
        scaled = min(480, max(1, math.ceil(width * 48 / height)))
        bgr = cv2.cvtColor(cv2.resize(rgb, (scaled, 48)), cv2.COLOR_RGB2BGR)
        pixels = np.zeros((1, 3, 48, max(320, scaled)), dtype=np.float32)
        pixels[0, :, :, :scaled] = (bgr.astype(np.float32).transpose(2, 0, 1) / 127.5) - 1
        scores = self.lines.run(None, {"x": pixels})[0][0]
        ids = scores.argmax(axis=1)
        starts = np.flatnonzero((ids != 0) & np.r_[True, ids[1:] != ids[:-1]])
        text = "".join(self.characters[ids[i]] for i in starts)
        text = re.sub("[^A-Z0-9]", "", text.upper())
        confidence = float(scores[starts, ids[starts]].mean()) if text else 0.0
        return text, confidence

    def readings(self, rgb):
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
        elif rgb.shape[2] == 4:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
        h, w = rgb.shape[:2]
        readings = {"crnn": self.indian.predict_scored(rgb), "cct": self._plate(rgb),
                    "line": self._line(rgb)}
        if h >= 4 and w / h < 3.2:
            middle = h // 2
            margin = max(1, round(0.04 * h))
            upper, lower = rgb[:middle+margin], rgb[middle-margin:]
            strip = np.hstack([cv2.resize(part, (w, middle)) for part in (upper, lower)])
            readings["unfolded"] = self._line(strip)
            top, top_conf = self._line(upper)
            bottom, bottom_conf = self._line(lower)
            readings["rows"] = (top + bottom, (top_conf + bottom_conf) / 2)
        # Recover faint strokes and avoid screws and borders near the outer edges.
        inset_x, inset_y = round(w * 0.035), round(h * 0.06)
        inner = rgb[inset_y:h-inset_y, inset_x:w-inset_x]
        gray = cv2.cvtColor(inner, cv2.COLOR_RGB2GRAY)
        contrast = cv2.createCLAHE(2.0, (4, 4)).apply(gray)
        enhanced = cv2.cvtColor(contrast, cv2.COLOR_GRAY2RGB)
        readings["tight"] = self._line(enhanced)
        h, w = gray.shape
        if rgb.shape[1] / rgb.shape[0] < 3.2 and h >= 6 and w >= 6:
            # The gap between rows has fewer vertical character strokes.
            center = h // 2
            radius = max(1, int(h * 0.09))
            gradient = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
            profile = gradient[:, w//6:5*w//6].mean(axis=1)
            profile = cv2.GaussianBlur(profile, (1, 5), 0).ravel()
            split = center - radius + int(profile[center-radius:center+radius+1].argmin())
            overlap = max(1, int(h * 0.04))
            parts = (enhanced[:split+overlap], enhanced[split-overlap:])
            strip = np.hstack([cv2.resize(part, (w, center)) for part in parts])
            readings["tight_rows"] = self._line(strip)
        return readings

    def predict(self, rgb):
        return select_reading(self.readings(rgb), self.weights)
