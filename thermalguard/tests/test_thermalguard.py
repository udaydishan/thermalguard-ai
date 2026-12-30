"""Run with: python -m pytest"""
import io
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import assess, compare, load_model, predictor, service, thermal
from app.radiometric import NotRadiometric, read_frame

ROOT = Path(__file__).resolve().parent.parent
FLIR = ROOT / "data" / "flir"
needs_data = pytest.mark.skipif(not FLIR.exists(), reason="FLIR dataset not in data/flir")


def photo(folder, index=-1):
    return sorted((FLIR / folder).glob("*.jpg"))[index].read_bytes()


def scene(hotspot=0.0, wheel=0.0, body=15.0):
    """Synthetic frame: 22 C room, a warm motor, optional hotspot and hot wheel."""
    temps = np.full((120, 160), 22.0) + np.random.default_rng(0).normal(0, 0.1, (120, 160))
    temps[30:90, 50:115] += body
    y, x = np.mgrid[:120, :160]
    temps += hotspot * np.exp(-((x - 75) ** 2 + (y - 55) ** 2) / 18)
    temps[50:70, 115:125] += body
    temps[30:90, 125:145] += wheel or body
    return temps


def measured(**kwargs):
    temps = scene(**kwargs)
    return thermal.features(temps, thermal.analyse(temps))


# ---- temperatures

@needs_data
def test_decoded_temperature_matches_the_number_printed_on_the_photo():
    # Printed by the camera: 23.3 and 41.9 deg C.
    files = sorted(FLIR.glob("*/*.jpg"))
    for index, printed in ((20 * 7, 23.3), (20 * 15, 41.9)):
        assert read_frame(files[index].read_bytes()).spot_c == pytest.approx(printed, abs=2.5)


def test_ordinary_image_is_not_radiometric():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, "JPEG")
    for data in (buffer.getvalue(), b"", b"\xff\xd8\xff\xe1\x00\x08FLIR\0", b"hello"):
        with pytest.raises(NotRadiometric):
            read_frame(data)


# ---- hotspots

def test_hotspot_is_found_where_it_is():
    found = thermal.analyse(scene(hotspot=20))
    assert len(found.hotspots) == 1
    assert np.hypot(found.hotspots[0].peak_xy[0] - 75, found.hotspots[0].peak_xy[1] - 55) < 3


def test_evenly_warm_motor_has_no_hotspot():
    assert thermal.analyse(scene()).hotspots == []


def test_hot_wheel_is_not_a_motor_hotspot():
    found = thermal.analyse(scene(wheel=200))
    assert found.hotspots == [] and len(found.external) == 1
    assert np.median(scene()[found.body]) == pytest.approx(37, abs=1)


def test_empty_scene_has_no_motor():
    assert not thermal.analyse(np.full((120, 160), 22.0)).found


# ---- severity, health, priority

@pytest.mark.parametrize("excess,level", [(0, 0), (0.9, 0), (1, 1), (3.9, 1), (4, 2), (15, 2), (15.1, 4)])
def test_severity_bands(excess, level):
    assert assess.difference_level(excess) == level


def test_health_falls_as_the_shaft_end_gets_hotter():
    base = measured()
    scores = [assess.assess({**base, "external_rise_c": r}, "FL")["score"] for r in (60, 75, 100, 200)]
    assert scores == sorted(scores, reverse=True) and scores[0] > 85 and scores[-1] < 45


def test_no_fault_class_is_called_healthy():
    for name in json.loads((ROOT / "models" / "class_names.json").read_text()):
        assert (predictor.fault_severity(name)["level"] == 0) == (name == "Noload")


def history(values, step):
    base, start = measured(), datetime(2026, 1, 1)
    rows = []
    for k, rise in enumerate(values):
        m = {**base, "body_rise_c": 10, "external_rise_c": rise}
        rows.append({"captured_at": start + k * step, "load": "FL", "measured": m, "assessment": assess.assess(m, "FL")})
    return rows


def test_heating_during_a_run_is_not_called_deterioration():
    trend = assess.progression(history(range(40, 60), timedelta(minutes=1)))
    assert trend["state"] == "Rising" and trend["kind"] == "within_run"


def test_rise_over_days_is_long_term_and_raises_priority():
    slow = history([68, 70, 72, 74, 76], timedelta(days=5))
    trend = assess.progression(slow)
    assert (trend["state"], trend["kind"]) == ("Rising", "long_term")
    assert trend["slope_c"] == pytest.approx(0.4, abs=0.01)
    asset = {"criticality": 3, "condition": assess.condition_now(slow)}
    urgent = assess.prioritise([{**asset, "progression": trend}])[0]
    calm = assess.prioritise([{**asset, "progression": {"state": "Stable", "kind": "long_term"}}])[0]
    assert urgent["priority"] < calm["priority"]


def test_steady_readings_are_stable():
    assert assess.progression(history([60, 61, 60, 61, 60, 61], timedelta(days=2)))["state"] == "Stable"


# ---- comparison

def test_comparison_ignores_camera_shift_and_room_temperature():
    before = scene()
    after = np.roll(scene(hotspot=10), (4, -6), (0, 1)) + 3
    result = compare.difference(before, after)
    assert result["housing_change_c"] == pytest.approx(0, abs=0.5)
    assert result["largest_rise_c"] == pytest.approx(9, abs=2)


# ---- web service

@pytest.fixture
def client(tmp_path, monkeypatch):
    from app import main, store
    monkeypatch.setattr(store, "DATA_DIR", tmp_path)
    return TestClient(main.app)


def add(client, name="Pump 1"):
    return client.post("/api/assets", json={"name": name, "criticality": 4}).json()["id"]


def upload(client, asset, data, **fields):
    return client.post("/api/inspections", data={"asset_id": asset, **fields}, files={"file": ("x.jpg", data, "image/jpeg")})


@needs_data
def test_full_journey(client, tmp_path):
    asset = add(client)
    good = upload(client, asset, photo("HFL"), load="FL").json()
    bad = upload(client, asset, photo("CFL"), load="FL").json()
    assert good["assessment"]["score"] > 85 and bad["assessment"]["score"] < 45
    assert client.get(f"/api/inspections/{bad['id']}/image/overlay").content[:4] == b"\x89PNG"
    pair = {"before": good["id"], "after": bad["id"]}
    assert client.get("/api/compare", params=pair).json()["shaft_end_change_c"] > 50
    assert client.get("/api/compare/map", params=pair).status_code == 200
    assert client.get("/api/maintenance").json()[0]["name"] == "Pump 1"
    assert len(client.get(f"/api/assets/{asset}").json()["history"]) == 2
    assert client.delete(f"/api/inspections/{bad['id']}").status_code == 204
    assert client.get(f"/api/inspections/{bad['id']}").status_code == 404
    assert len(list((tmp_path / "uploads").iterdir())) == 1


@needs_data
def test_healthy_motor_with_unknown_load_is_not_flagged():
    for folder in ("HNL", "HML", "HFL"):
        assert service.analyse(photo(folder))["assessment"]["level"] < 2


@needs_data
def test_removing_equipment_removes_its_inspections_and_photos(client, tmp_path):
    asset, other = add(client), add(client, "Pump 2")
    gone = upload(client, asset, photo("HML"), load="ML").json()["id"]
    kept = upload(client, other, photo("HML"), load="ML").json()["id"]
    assert client.delete(f"/api/assets/{asset}").status_code == 204
    assert client.get(f"/api/inspections/{gone}").status_code == 404
    assert client.get(f"/api/inspections/{kept}").status_code == 200
    assert len(list((tmp_path / "uploads").iterdir())) == 1
    assert client.delete(f"/api/assets/{asset}").status_code == 404


def test_bad_requests(client):
    asset = add(client)
    assert client.post("/api/assets", json={"name": "Pump 1"}).status_code == 409
    assert client.post("/api/assets", json={"name": "  "}).status_code == 400
    assert upload(client, asset, b"not an image").status_code == 400
    assert upload(client, asset, b"").status_code == 400
    assert upload(client, 999, b"x").status_code == 404
    assert client.get("/api/compare", params={"before": 1, "after": 2}).status_code == 404
    assert client.get("/").status_code == 200


@needs_data
def test_film_frames_match_the_inspections(client):
    asset = add(client)
    assert client.get(f"/api/assets/{asset}/film").json()["items"] == []
    assert client.get(f"/api/assets/{asset}/film.bin").content == b""

    photos = [photo("CML", n) for n in (0, 1)]
    ids = [upload(client, asset, data, load="ML").json()["id"] for data in photos]
    film = client.get(f"/api/assets/{asset}/film").json()
    raw = np.frombuffer(client.get(f"/api/assets/{asset}/film.bin").content, "<u2").reshape(-1, 120, 160)
    assert film["frames"] == len(raw) == 2
    for item in film["items"]:
        source = read_frame(photos[ids.index(item["id"])]).temps
        assert np.abs(raw[item["frame"]] / 80 - 60 - source).max() < 0.01

    pair = {"before": ids[0], "after": ids[1]}
    field = np.frombuffer(client.get("/api/compare/field", params=pair).content, "<f4")
    inside = field[field > -900]
    assert field.size == 160 * 120 and inside.size > 1000
    assert abs(np.median(inside)) < 3                                   # seconds apart
    assert client.get("/api/assets/9999/film").status_code == 404
    assert client.get("/api/compare/field", params={**pair, "after": 9999}).status_code == 404


def test_a_classified_winding_fault_reaches_the_maintenance_list():
    when = datetime(2026, 1, 1)
    fault = {"id": 1, "captured_at": when, "load": None, "assessment": {"rated": False, "score": None, "level": 0},
             "classification": {"level": 3, "confidence": 0.98, "reason": "Winding short circuit, 50 %."}}
    flir = {"id": 2, "captured_at": when + timedelta(days=1), "load": "ML", "classification": None,
            "assessment": {"rated": True, "score": 95, "level": 0, "reason": "Normal."}}
    healthy = {**fault, "id": 3, "captured_at": when + timedelta(days=2), "classification": {**fault["classification"], "level": 0}}

    def priority(*history):
        return assess.prioritise([{"id": 1, "criticality": 3, "condition": assess.condition_now(list(history)), "progression": {}}])[0]

    assert priority(fault)["priority"] == "P2" and "Winding" in priority(fault)["why"][0]
    assert priority(fault, flir)["priority"] == "P2"            # temperatures do not rule it out
    assert priority(fault, flir, healthy)["priority"] == "P4"
    assert priority(healthy)["priority"] == "–"


# ---- fault classifier (loads TensorFlow)

def test_unrelated_image_is_refused_and_not_saved(client):
    buffer = io.BytesIO()
    Image.new("RGB", (300, 300)).save(buffer, "PNG")
    response = upload(client, add(client), buffer.getvalue())
    assert response.status_code == 422
    assert client.get("/api/assets").json()[0]["inspections"] == 0


@pytest.mark.skipif(not (predictor.MODEL_DIR.parent / "data" / "raw").is_dir(), reason="winding dataset not present")
def test_classifier_recognises_one_photo_of_every_class():
    folders = [p for p in (predictor.MODEL_DIR.parent / "data" / "raw").iterdir() if p.is_dir()]
    assert len(folders) == 11
    for folder in folders:
        photo = sorted(folder.glob("*.bmp"))[0]
        assert predictor.predict_image(Image.open(photo))["predicted_class"] == folder.name
