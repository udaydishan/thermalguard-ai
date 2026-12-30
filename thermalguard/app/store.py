"""SQLite history of assets and inspections."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("THERMALGUARD_DATA", BASE_DIR / "data"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, location TEXT NOT NULL DEFAULT '',
    criticality INTEGER NOT NULL DEFAULT 3 CHECK (criticality BETWEEN 1 AND 5),
    insulation_class TEXT NOT NULL DEFAULT 'B', notes TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    captured_at TEXT NOT NULL, load TEXT, load_source TEXT NOT NULL, image TEXT NOT NULL,
    source_name TEXT NOT NULL, measured TEXT NOT NULL, assessment TEXT NOT NULL, classification TEXT,
    UNIQUE (asset_id, image));
CREATE INDEX IF NOT EXISTS by_asset_time ON inspections (asset_id, captured_at);
"""


@contextmanager
def connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DATA_DIR / "thermalguard.db")
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    try:
        with db:
            yield db
    finally:
        db.close()


def _inspection(row):
    item = dict(row)
    item["captured_at"] = datetime.fromisoformat(item["captured_at"])
    for key in ("measured", "assessment", "classification"):
        item[key] = json.loads(item[key]) if item[key] else None
    return item


def assets(db):
    return [dict(r) for r in db.execute("SELECT * FROM assets ORDER BY name")]


def asset(db, asset_id):
    row = db.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
    return dict(row) if row else None


def add_asset(db, name, location="", criticality=3, insulation_class="B", notes=""):
    return db.execute(
        "INSERT INTO assets (name, location, criticality, insulation_class, notes) VALUES (?,?,?,?,?)",
        (name, location, criticality, insulation_class, notes)).lastrowid


def add_inspection(db, asset_id, captured_at, load, load_source, image, source_name,
                   measured, assessment, classification=None):
    return db.execute(
        "INSERT INTO inspections (asset_id, captured_at, load, load_source, image, source_name,"
        " measured, assessment, classification) VALUES (?,?,?,?,?,?,?,?,?)",
        (asset_id, captured_at.isoformat(), load, load_source, str(image), source_name,
         json.dumps(measured), json.dumps(assessment),
         json.dumps(classification) if classification else None)).lastrowid


def inspections(db, asset_id):
    return [_inspection(r) for r in db.execute(
        "SELECT * FROM inspections WHERE asset_id = ? ORDER BY captured_at, id", (asset_id,))]


def inspection(db, inspection_id):
    row = db.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
    return _inspection(row) if row else None
