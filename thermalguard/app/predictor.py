"""Component and winding-fault classifiers (EfficientNetB0).

Trained on the Najafi et al. induction-motor dataset: one motor, one camera.
A softmax always picks a class, even for a black frame, so every image is first
checked against that training domain and refused when it does not belong.
"""
import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
IMG_SIZE = (224, 224)

# Similarity to one typical training image per class: dataset images score 0.95 or
# more, everything else tried (FLIR photos, diagrams, noise, blank) at most 0.56.
MIN_DOMAIN_SIMILARITY = 0.74

_lock = threading.Lock()

# Shorted turns in percent come from the class name (A10 = 10 % of phase A).
FAULT_SEVERITY = {"10": (1, "Minor"), "30": (2, "Moderate"), "50": (3, "Serious")}


@lru_cache(maxsize=1)
def load():
    import tensorflow as tf
    read = lambda name: json.loads((MODEL_DIR / name).read_text())
    return {
        "component": tf.keras.models.load_model(MODEL_DIR / "component_classifier.keras", compile=False),
        "winding": tf.keras.models.load_model(MODEL_DIR / "winding_fault_classifier.keras", compile=False),
        "component_classes": read("component_class_names.json"),
        "winding_classes": read("winding_class_names.json"),
        "domain": np.load(MODEL_DIR / "training_domain.npy"),
    }


def preprocess_image(image):
    image = image.convert("RGB").resize(IMG_SIZE)
    return np.asarray(image, dtype=np.float32)[None]


def fault_severity(predicted_class):
    """No fault class is ever reported as healthy."""
    if predicted_class == "Noload":
        return {"level": 0, "severity": "Normal", "reason": "Healthy reference class."}
    if predicted_class in ("Fan", "Rotor-0"):
        what = "Cooling-fan failure" if predicted_class == "Fan" else "Stuck rotor"
        return {"level": 3, "severity": "Serious", "reason": f"{what}. The dataset has no finer grading."}
    level, name = FAULT_SEVERITY[predicted_class[-2:]]
    phases = predicted_class[:-2].replace("&", ", ")
    return {"level": level, "severity": name,
            "reason": f"Winding short circuit, {predicted_class[-2:]} % (phase {phases})."}


def domain_similarity(batch, models):
    pooled = models["component"].get_layer("efficientnetb0")(batch, training=False).numpy().mean((1, 2))[0]
    return float((models["domain"] @ (pooled / np.linalg.norm(pooled))).max())


def predict_image(image):
    batch = preprocess_image(image)
    with _lock:
        models = load()
        similarity = domain_similarity(batch, models)
        if similarity < MIN_DOMAIN_SIMILARITY:
            return {"supported": False, "similarity": round(similarity, 3),
                    "reason": "This image does not look like the images the fault classifier was trained on, "
                              "so no fault class is given."}
        first = models["component"](batch, training=False).numpy()[0]
        component = models["component_classes"][int(first.argmax())]
        probabilities = {c: float(p) for c, p in zip(models["component_classes"], first)}
        predicted, confidence, stage = component, float(first.max()), "component_classifier"
        if component == "Winding":
            second = models["winding"](batch, training=False).numpy()[0]
            predicted = models["winding_classes"][int(second.argmax())]
            # Both stages have to be right, so the confidences multiply.
            confidence = float(first.max() * second.max())
            probabilities = {c: float(p) for c, p in zip(models["winding_classes"], second)}
            stage = "winding_fault_classifier"
        predicted = {"Normal": "Noload", "Rotor": "Rotor-0"}.get(predicted, predicted)
    return {"supported": True, "similarity": round(similarity, 3), "component": component,
            "component_confidence": float(first.max()), "predicted_class": predicted,
            "confidence": confidence, "probabilities": probabilities, "stage": stage,
            **fault_severity(predicted)}


def gradcam(image, result):
    """Grad-CAM overlay (RGB array) for a supported result."""
    from app.gradcam import create_gradcam_overlay
    with _lock:
        models = load()
        if result["stage"] == "winding_fault_classifier":
            return create_gradcam_overlay(image, models["winding"],
                                          models["winding_classes"].index(result["predicted_class"]))
        return create_gradcam_overlay(image, models["component"],
                                      models["component_classes"].index(result["component"]))
