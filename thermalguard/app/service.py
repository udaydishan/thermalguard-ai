"""Analyse one image. Shared by the API and the dataset import."""
import io
from datetime import datetime

from PIL import Image

from app import assess, load_model, thermal
from app.radiometric import NotRadiometric, read_frame

MAX_PIXELS = 40_000_000


class BadImage(ValueError):
    pass


def open_image(data):
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise BadImage("The image is too large.")
        image.load()
        return image.convert("RGB")
    except BadImage:
        raise
    except Exception as exc:
        raise BadImage("The file could not be read as an image.") from exc


def analyse(data, load=None, insulation_class=None, captured_at=None):
    """Temperatures when the file has them, otherwise the fault classifier."""
    image = open_image(data)
    try:
        frame = read_frame(data)
    except NotRadiometric:
        from app import predictor
        return {"mode": "classification", "captured_at": captured_at or datetime.now().replace(microsecond=0),
                "load": load, "load_source": "given" if load else "unknown",
                "measured": {"motor_found": False},
                "assessment": {"rated": False, "score": None, "status": "Not rated", "level": 0,
                               "severity": "Not rated", "findings": [],
                               "reason": "The image holds colours, not temperatures, so hotspots and health "
                                         "cannot be measured. Upload the original FLIR file."},
                "classification": predictor.predict_image(image)}

    found = thermal.analyse(frame.temps)
    measured = thermal.features(frame.temps, found)
    measured.update(camera=frame.camera, emissivity=round(frame.emissivity, 3), note=found.note,
                    shapes=thermal.shapes(found),
                    hotspots=[{"peak_c": r.peak_c, "rise_c": r.rise_c, "xy": r.peak_xy,
                               "area_percent": 100 * r.area_fraction} for r in found.hotspots])
    source, compare_load = "given", load
    if not load:
        load, confidence = load_model.estimate(measured)
        source = "estimated" if load else "unknown"
        measured["load_confidence"] = confidence
        # Medium and full load are often confused, so an estimated load is held
        # to the full-load reference: fewer false alarms, less sensitivity.
        compare_load = "FL" if load in ("ML", "FL") else load
    return {"mode": "thermal", "captured_at": captured_at or frame.captured_at or datetime.now().replace(microsecond=0),
            "load": load, "load_source": source, "measured": measured,
            "assessment": assess.assess(measured, compare_load, insulation_class), "classification": None}
