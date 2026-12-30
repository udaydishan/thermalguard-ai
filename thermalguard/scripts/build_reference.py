"""Build config/healthy_reference.json and models/load_model.json from the FLIR
dataset, and write the evaluation to docs/evaluation.json.

    python scripts/build_reference.py [dataset folder]

Folders: H = healthy bearing, C = corroded bearing; NL / ML / FL = load.
https://data.mendeley.com/datasets/pymtdhfzbj/2
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app import assess, thermal
from app.load_model import inputs
from app.radiometric import read_frame

LOADS = ["NL", "ML", "FL"]
KEYS = ["body_rise_c", "external_rise_c"]


def read(folder):
    rows = []
    for state in "HC":
        for load in LOADS:
            files = sorted((folder / f"{state}{load}").glob("*.jpg"))
            if not files:
                sys.exit(f"No images in {folder / (state + load)}")
            for k, path in enumerate(files):
                frame = read_frame(path.read_bytes())
                rows.append({"state": state, "load": load, "block": k * 10 // len(files),
                             "m": thermal.features(frame.temps, thermal.analyse(frame.temps))})
    return rows


def reference(rows):
    out = {}
    for load in LOADS:
        chosen = [r["m"] for r in rows if r["state"] == "H" and r["load"] == load]
        out[load] = {"images": len(chosen), **{
            key: {"median": round(float(np.median([m[key] for m in chosen])), 2),
                  "p95": round(float(np.percentile([m[key] for m in chosen], 95)), 2)} for key in KEYS}}
    return out


def fit(rows):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    return model.fit([inputs(r["m"]) for r in rows], [r["load"] for r in rows])


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "flir"
    every = read(folder)
    rows = [r for r in every if r["m"]["motor_found"]]
    report = {"images": len(every), "motor_found": len(rows)}

    # Severity check: the reference is built from alternate time blocks of the
    # healthy motor and tested on the blocks it has not seen.
    built = reference([r for r in rows if r["block"] % 2 == 0])
    report["flagged_moderate_or_worse"] = {}
    for state in "HC":
        for load in LOADS:
            test = [r for r in rows if r["state"] == state and r["load"] == load
                    and (state == "C" or r["block"] % 2)]
            results = [assess.assess(r["m"], load, "B", built) for r in test]
            report["flagged_moderate_or_worse"][state + load] = {
                "images": len(test), "flagged": sum(a["level"] >= 2 for a in results),
                "median_health": float(np.median([a["score"] for a in results]))}

    # Load estimate: train on one motor, test on the other.
    report["load_estimate_other_motor"] = {}
    for train, test in ("HC", "CH"):
        held = [r for r in rows if r["state"] == test]
        guess = fit([r for r in rows if r["state"] == train]).predict([inputs(r["m"]) for r in held])
        truth = [r["load"] for r in held]
        report["load_estimate_other_motor"][f"train {train}, test {test}"] = {
            "accuracy": round(float(np.mean(guess == np.array(truth))), 3),
            "confusion_NL_ML_FL": confusion_matrix(truth, guess, labels=LOADS).tolist()}

    (ROOT / "config" / "healthy_reference.json").write_text(json.dumps(reference(rows), indent=2))
    model = fit(rows)
    scale, linear = model[0], model[1]
    (ROOT / "models" / "load_model.json").write_text(json.dumps({
        "classes": list(linear.classes_), "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
        "coef": linear.coef_.tolist(), "intercept": linear.intercept_.tolist()}, indent=2))
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
