"""Train and evaluate the component and winding-fault classifiers.

    python scripts/train_fault_models.py [dataset folder] [--out models/new]

Dataset: https://data.mendeley.com/datasets/m4sbt8hbvk with one folder per class
(A10 ... A&C&B30, Fan, Noload, Rotor-0). Default folder: data/raw.

EfficientNetB0 with its ImageNet weights turns each image into 1,280 features, and a
regularised linear layer is fitted for each stage. With 369 images this is far more
reliable than training the network itself, and takes about a minute.

Accuracy is measured three ways, always on images the model has not seen:
  * 5-fold cross-validation
  * later photos: train on the first 70% of each class, test on the last 30%
  * two shortcuts (average brightness only, background only). If these also score
    well, the classes can be told apart without looking at the fault.
The saved models are then fitted on all images. They go to models/new/ and never
overwrite the ones in use.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEED, SIZE, BATCH = 42, (224, 224), 16
COMPONENT = {"Noload": "Normal", "Fan": "Fan", "Rotor-0": "Rotor"}      # everything else: Winding
BACK = {v: k for k, v in COMPONENT.items()}
SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png"}


def read_folder(folder):
    """Images in shooting order within each class, without exact duplicates."""
    from PIL import Image
    images, labels, seen, repeats = [], [], set(), 0
    order = lambda p: (p.parent.name, [int(n) for n in re.findall(r"\d+", p.stem)], p.stem)
    for path in sorted(folder.glob("*/*"), key=order):
        if path.suffix.lower() not in SUFFIXES:
            continue
        image = Image.open(path).convert("RGB")
        digest = hashlib.sha256(image.tobytes()).digest()
        if digest in seen:
            repeats += 1
            continue
        seen.add(digest)
        images.append(np.asarray(image.resize(SIZE), np.uint8))
        labels.append(path.parent.name)
    return np.array(images), np.array(labels), repeats


def components(fault):
    return np.array([COMPONENT.get(v, "Winding") for v in fault])


def fit_linear(x, y):
    """Class names, weights and biases of a linear softmax layer on raw features."""
    from sklearn.linear_model import LogisticRegression
    mean, scale = x.mean(0), x.std(0) + 1e-6
    model = LogisticRegression(C=0.1, max_iter=3000).fit((x - mean) / scale, y)
    weights = model.coef_ / scale
    return list(model.classes_), weights.T.astype(np.float32), (model.intercept_ - weights @ mean).astype(np.float32)


def fit_stages(x, fault):
    part = components(fault)
    winding = part == "Winding"
    return fit_linear(x, part), fit_linear(x[winding], fault[winding])


def predict_stages(stages, x):
    """Both stages together, as the app uses them."""
    first, second = (np.array(classes)[(x @ w + b).argmax(1)] for classes, w, b in stages)
    return np.array([s if f == "Winding" else BACK[f] for f, s in zip(first, second)])


def later_photos(fault):
    test = np.zeros(len(fault), bool)
    for name in set(fault):
        index = np.where(fault == name)[0]
        test[index[round(len(index) * 0.7):]] = True
    return ~test, test


def score(truth, predicted):
    healthy = truth == "Noload"
    return {"images": len(truth), "accuracy": round(float((truth == predicted).mean()), 4),
            "faulty_called_healthy": int((predicted[~healthy] == "Noload").sum()), "faulty": int((~healthy).sum()),
            "healthy_called_faulty": int((predicted[healthy] != "Noload").sum()), "healthy": int(healthy.sum())}


def cross_validate(x, fault):
    from sklearn.model_selection import StratifiedKFold
    predicted = np.empty_like(fault)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, fault):
        predicted[test] = predict_stages(fit_stages(x[train], fault[train]), x[test])
    return predicted


def save_model(path, base, stage):
    import tensorflow as tf
    classes, weights, bias = stage
    head = tf.keras.layers.Dense(len(classes), activation="softmax")
    model = tf.keras.Sequential([tf.keras.Input((*SIZE, 3)), base, tf.keras.layers.GlobalAveragePooling2D(), head])
    head.set_weights([weights, bias])
    model.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "new")
    args = parser.parse_args()
    if not args.folder.is_dir():
        sys.exit(f"Dataset folder not found: {args.folder}")

    from sklearn.metrics import confusion_matrix
    import tensorflow as tf
    images, fault, repeats = read_folder(args.folder)
    if not len(images):
        sys.exit("No images found.")
    names = sorted(set(fault))
    print(f"{len(images)} images, {repeats} duplicates removed, classes: {names}")

    base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(*SIZE, 3))
    base.trainable = False
    features = lambda x: base.predict(x.astype(np.float32), batch_size=BATCH, verbose=0).mean((1, 2))
    x = features(images)

    predicted = cross_validate(x, fault)
    train, test = later_photos(fault)
    brightness = images.mean((1, 2))                                    # three numbers per image
    background = images.copy()
    background[:, 55:215, 20:195] = 0                                   # the motor is always inside this box
    report = {
        "duplicates_removed": repeats,
        "cross_validation": score(fault, predicted),
        "later_photos": score(fault[test], predict_stages(fit_stages(x[train], fault[train]), x[test])),
        "shortcuts": {"average_brightness_only": score(fault, cross_validate(brightness, fault)),
                      "background_only": score(fault, cross_validate(features(background), fault))},
        "confusion": {"labels": names, "rows_true": confusion_matrix(fault, predicted, labels=names).tolist()}}

    args.out.mkdir(parents=True, exist_ok=True)
    for stage, name in zip(fit_stages(x, fault), ("component", "winding")):
        file = {"component": "component_classifier", "winding": "winding_fault_classifier"}[name]
        save_model(args.out / f"{file}.keras", base, stage)
        (args.out / f"{name}_class_names.json").write_text(json.dumps(stage[0], indent=4))
    # One typical image per class, used by the app to refuse images of anything else.
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    typical = [np.where(fault == c)[0][(unit[fault == c] @ unit[fault == c].mean(0)).argmax()] for c in names]
    np.save(args.out / "training_domain.npy", unit[typical].astype(np.float32))
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2))
    for title, result in (("5-fold", report["cross_validation"]), ("later photos", report["later_photos"]),
                          *report["shortcuts"].items()):
        print(f"{title}: {result}")


if __name__ == "__main__":
    main()
