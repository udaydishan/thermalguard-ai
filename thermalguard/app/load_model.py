"""Estimate the motor load from temperature when the user does not state it."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parent.parent / "models" / "load_model.json"


def inputs(measured):
    return [measured["body_rise_c"], float(np.log1p(max(0, measured["external_rise_c"])))]


@lru_cache(maxsize=1)
def _model():
    return {k: np.array(v) for k, v in json.loads(PATH.read_text()).items()}


def estimate(measured):
    """(load code, probability), or (None, 0) without a motor."""
    if not measured.get("motor_found") or not PATH.exists():
        return None, 0.0
    m = _model()
    logits = m["coef"] @ ((np.array(inputs(measured)) - m["mean"]) / m["scale"]) + m["intercept"]
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return str(m["classes"][p.argmax()]), float(p.max())
