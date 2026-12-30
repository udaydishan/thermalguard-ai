import io
import logging
import os
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from pydantic import BaseModel, Field

from app import assess, compare, images, service, store, thermal
from app.radiometric import NotRadiometric, read_frame

BASE_DIR = Path(__file__).resolve().parent.parent
MAX_BYTES = 20 * 1024 * 1024
SUFFIX = {"JPEG": ".jpg", "PNG": ".png", "BMP": ".bmp", "TIFF": ".tif", "WEBP": ".webp"}

def warm_up():
    """Load the fault classifier early; the first photo would otherwise wait for it."""
    try:
        from app import predictor
        predictor.predict_image(Image.new("RGB", (224, 224)))
    except Exception:                                   # FLIR photos do not need it
        logging.getLogger("uvicorn.error").exception("The fault classifier could not be loaded")


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="ThermalGuard AI", version="3.0.0", lifespan=lifespan,
              description="Thermal condition monitoring for induction motors")

# The page is served by this app, so CORS is only needed for a separate frontend:
# THERMALGUARD_ORIGINS="http://localhost:3000"
origins = [o.strip() for o in os.environ.get("THERMALGUARD_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

Load = Literal["", "NL", "ML", "FL"]


class NewAsset(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    location: str = Field("", max_length=120)
    criticality: int = Field(3, ge=1, le=5)
    insulation_class: Literal["A", "B", "F", "H"] = "B"


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})


@app.get("/api/health")
def health():
    return {"status": "online", "version": app.version, "reference_loaded": bool(assess.healthy_reference())}


# ------------------------------------------------------------------ helpers

def read_upload(file: UploadFile) -> bytes:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 20 MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    return data


def run_analysis(data, **options):
    try:
        return service.analyse(data, **options)
    except service.BadImage as exc:
        raise HTTPException(400, str(exc)) from exc


def parse_time(text):
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError as exc:
        raise HTTPException(400, "The capture time is not a valid date and time.") from exc


def need_asset(db, asset_id):
    asset = store.asset(db, asset_id)
    if not asset:
        raise HTTPException(404, "This equipment does not exist.")
    return asset


def need_inspection(inspection_id):
    with store.connect() as db:
        item = store.inspection(db, inspection_id)
    if not item:
        raise HTTPException(404, "This inspection does not exist.")
    return item


def image_bytes(item):
    path = (store.DATA_DIR / item["image"]).resolve()
    if store.DATA_DIR.resolve() not in path.parents:
        raise HTTPException(404, "The image file is missing.")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise HTTPException(404, "The image file is missing.") from exc


def temperatures(item):
    try:
        return read_frame(image_bytes(item)).temps
    except NotRadiometric as exc:
        raise HTTPException(409, "This image has no temperature data.") from exc


def describe(asset, history):
    condition = assess.condition_now(history)
    if condition["latest"]:
        condition["latest"] = {k: condition["latest"][k] for k in ("id", "captured_at", "load")}
    return {**asset, "inspections": len(history), "condition": condition,
            "progression": assess.progression(history, asset["insulation_class"])}


# --------------------------------------------------------------- equipment

@app.get("/api/assets")
def list_assets():
    with store.connect() as db:
        return [{**a, "inspections": db.execute("SELECT COUNT(*) FROM inspections WHERE asset_id = ?",
                                                (a["id"],)).fetchone()[0]} for a in store.assets(db)]


@app.post("/api/assets", status_code=201)
def create_asset(asset: NewAsset):
    name = asset.name.strip()
    if not name:
        raise HTTPException(400, "The equipment needs a name.")
    try:
        with store.connect() as db:
            new_id = store.add_asset(db, name, asset.location.strip(), asset.criticality, asset.insulation_class)
            return store.asset(db, new_id)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "Equipment with this name already exists.") from exc


@app.get("/api/assets/{asset_id}")
def asset_history(asset_id: int):
    with store.connect() as db:
        asset = need_asset(db, asset_id)
        history = store.inspections(db, asset_id)
    keys = ("ambient_c", "body_mean_c", "body_max_c", "body_rise_c", "external_peak_c", "hotspot_rise_c")
    return {**describe(asset, history), "history": [
        {"id": i["id"], "captured_at": i["captured_at"], "load": i["load"], "load_source": i["load_source"],
         "source_name": i["source_name"], "score": i["assessment"]["score"], "status": i["assessment"]["status"],
         "severity": i["assessment"]["severity"], **{k: i["measured"].get(k) for k in keys}} for i in history]}


FILM_FRAMES = 300


@lru_cache(maxsize=2 * FILM_FRAMES)
def film_frame(path, _size):
    """One frame as 160x120 little-endian uint16, in eightieths of a degree above -60."""
    try:
        temps = read_frame(Path(path).read_bytes()).temps
    except (OSError, NotRadiometric):
        return None
    if temps.shape != (120, 160):
        temps = cv2.resize(temps, (160, 120), interpolation=cv2.INTER_AREA)
    return np.clip(np.rint((temps + 60) * 80), 0, 65535).astype("<u2").tobytes()


def film(asset_id):
    with store.connect() as db:
        asset = need_asset(db, asset_id)
        history = store.inspections(db, asset_id)
    frames = []
    for item in history[-FILM_FRAMES:]:
        path = store.DATA_DIR / item["image"]
        size = path.stat().st_size if path.is_file() else 0
        frames.append((item, film_frame(str(path), size) if item["measured"].get("camera") else None))
    return asset, history, frames


@app.get("/api/assets/{asset_id}/film")
def asset_film(asset_id: int):
    """Everything the stage needs except the temperatures themselves."""
    asset, history, frames = film(asset_id)
    position, items = 0, []
    for item, data in frames:
        item.pop("image")
        items.append({**item, "frame": position if data else None})
        position += data is not None
    return {**describe(asset, history), "items": items, "frames": position}


@app.get("/api/assets/{asset_id}/film.bin")
def asset_film_data(asset_id: int):
    """uint16 per pixel: value / 80 - 60 = deg C."""
    return Response(b"".join(data for _, data in film(asset_id)[2] if data), media_type="application/octet-stream")


# -------------------------------------------------------------- inspections

@app.post("/api/predict")
def predict(file: UploadFile = File(...), load: Load = Form("")):
    """Analyse without saving."""
    return run_analysis(read_upload(file), load=load or None)


@app.post("/api/inspections", status_code=201)
def create_inspection(file: UploadFile = File(...), asset_id: int = Form(...),
                      load: Load = Form(""), captured_at: str = Form("")):
    data = read_upload(file)
    when = parse_time(captured_at)
    with store.connect() as db:
        asset = need_asset(db, asset_id)
    result = run_analysis(data, load=load or None, captured_at=when, insulation_class=asset["insulation_class"])
    if result["classification"] and not result["classification"]["supported"]:
        raise HTTPException(422, "This is not a usable motor thermal image: it has no temperature data and does "
                                 "not resemble the images the fault classifier knows. It was not saved.")

    suffix = SUFFIX.get(Image.open(io.BytesIO(data)).format, ".img")
    folder = store.DATA_DIR / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}{suffix}"
    path.write_bytes(data)
    try:
        with store.connect() as db:
            new_id = store.add_inspection(
                db, asset_id, result["captured_at"], result["load"], result["load_source"],
                path.relative_to(store.DATA_DIR), Path(file.filename or "upload").name[:120],
                result["measured"], result["assessment"], result["classification"])
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return get_inspection(new_id)


@app.get("/api/inspections/{inspection_id}")
def get_inspection(inspection_id: int):
    item = need_inspection(inspection_id)
    item.pop("image")
    return item


def remove_upload(item):
    if item["image"].startswith("uploads/"):          # imported dataset files stay
        (store.DATA_DIR / item["image"]).unlink(missing_ok=True)


@app.delete("/api/assets/{asset_id}", status_code=204)
def delete_asset(asset_id: int):
    """Remove the equipment and every inspection of it."""
    with store.connect() as db:
        need_asset(db, asset_id)
        items = store.inspections(db, asset_id)
        db.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
    for item in items:
        remove_upload(item)


@app.delete("/api/inspections/{inspection_id}", status_code=204)
def delete_inspection(inspection_id: int):
    item = need_inspection(inspection_id)
    with store.connect() as db:
        db.execute("DELETE FROM inspections WHERE id = ?", (inspection_id,))
    remove_upload(item)


@app.get("/api/inspections/{inspection_id}/image/{kind}")
def inspection_image(inspection_id: int, kind: Literal["photo", "overlay", "gradcam"]):
    item = need_inspection(inspection_id)
    headers = {"Cache-Control": "private, max-age=3600"}
    if kind == "photo":
        image_bytes(item)
        return FileResponse(store.DATA_DIR / item["image"], headers=headers)
    if kind == "overlay":
        temps = temperatures(item)
        return Response(images.overlay(temps, thermal.analyse(temps)), media_type="image/png", headers=headers)
    if not item["classification"]:
        raise HTTPException(409, "Grad-CAM is only available for classified images.")
    from app import predictor
    source = service.open_image(image_bytes(item))
    picture = cv2.resize(predictor.gradcam(source, item["classification"]), source.size)   # the photo's own shape
    return Response(cv2.imencode(".png", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))[1].tobytes(),
                    media_type="image/png", headers=headers)


# --------------------------------------------------------------- comparison

def compare_pair(before: int, after: int):
    a, b = need_inspection(before), need_inspection(after)
    result = compare.difference(temperatures(a), temperatures(b))
    if result is None:
        raise HTTPException(409, "The motor could not be matched between these two images.")
    return a, b, result


@app.get("/api/compare")
def compare_inspections(before: int, after: int):
    a, b, result = compare_pair(before, after)
    warnings = []
    if a["asset_id"] != b["asset_id"]:
        warnings.append("These are different machines, so the map shows differences between motors, not a change.")
    if a["load"] != b["load"]:
        warnings.append("The loads differ. Part of the change is caused by the load itself.")
    if result["overlap"] < 0.75:
        warnings.append(f"The camera position changed: only {result['overlap']:.0%} of the motor overlaps.")
    change = lambda key: (None if a["measured"].get(key) is None or b["measured"].get(key) is None
                          else b["measured"][key] - a["measured"][key])
    scores = a["assessment"]["score"], b["assessment"]["score"]
    return {"before": before, "after": after, "overlap": result["overlap"], "warnings": warnings,
            "housing_change_c": result["housing_change_c"], "largest_rise_c": result["largest_rise_c"],
            "shaft_end_change_c": change("external_peak_c"), "ambient_change_c": change("ambient_c"),
            "health_change": None if None in scores else scores[1] - scores[0],
            "scale_c": images.change_map(result)[1]}


@app.get("/api/compare/map")
def compare_map(before: int, after: int):
    return Response(images.change_map(compare_pair(before, after)[2])[0], media_type="image/png")


@app.get("/api/compare/field")
def compare_field(before: int, after: int):
    """Aligned temperature change as 160x120 float32; -999 outside the motor."""
    result = compare_pair(before, after)[2]
    field = np.where(result["body"] & np.isfinite(result["delta"]), result["delta"], -999).astype("<f4")
    if field.shape != (120, 160):
        field = cv2.resize(field, (160, 120), interpolation=cv2.INTER_NEAREST)
    return Response(field.tobytes(), media_type="application/octet-stream")


# -------------------------------------------------------------- maintenance

@app.get("/api/maintenance")
def maintenance():
    with store.connect() as db:
        rows = [describe(a, store.inspections(db, a["id"])) for a in store.assets(db)]
    return assess.prioritise(rows)
