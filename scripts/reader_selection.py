"""Rank complete OCR hypotheses using agreement, visual confidence and plate format."""
import math
import re

import numpy as np

from .ocr_metrics import edit_distance

COMMON_FORMAT = re.compile(r"(?:[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}|[0-9]{2}BH[0-9]{4}[A-Z]{1,2})")


def candidate_features(readings):
    families = {"crnn": [], "cct": [], "paddle": []}
    for name, (text, confidence) in readings.items():
        if not text:
            continue
        if text.startswith("IND") and COMMON_FORMAT.fullmatch(text[3:]):
            text = text[3:]
        family = name if name in ("crnn", "cct") else "paddle"
        families[family].append((text, confidence))

    candidates = dict.fromkeys(text for group in families.values() for text, _ in group)
    for text in candidates:
        features = [1.0, float(bool(COMMON_FORMAT.fullmatch(text)))]
        for group in families.values():
            exact = [confidence for other, confidence in group if other == text]
            p = min(0.999, max(0.001, max(exact, default=0.5)))
            agreement = max(
                ((1 - edit_distance(other, text) / max(len(text), len(other))) * confidence
                 for other, confidence in group), default=0.0)
            features.extend([float(bool(exact)), math.log(p / (1 - p)), agreement])
        paddle = families["paddle"]
        features.append(sum(other == text for other, _ in paddle) / max(1, len(paddle)))
        yield text, np.asarray(features)


def select_reading(readings, weights):
    scored = ((float(np.dot(features, weights)), text) for text, features in candidate_features(readings))
    return max(scored, key=lambda item: item[0], default=(0, ""))[1]
