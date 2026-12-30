"""Load the FLIR dataset into the inspection history as two motors.

    python scripts/import_dataset.py [dataset folder inside data/]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import service, store

MOTORS = {"H": "Dataset motor H (healthy bearing)", "C": "Dataset motor C (corroded bearing)"}


def main():
    folder = (Path(sys.argv[1]) if len(sys.argv) > 1 else store.DATA_DIR / "flir").resolve()
    if store.DATA_DIR.resolve() not in folder.parents:
        sys.exit(f"Put the dataset inside {store.DATA_DIR} first, so the images stay with the history.")
    with store.connect() as db:
        known = {a["name"]: a["id"] for a in store.assets(db)}
        done = {r[0] for r in db.execute("SELECT image FROM inspections")}
        added = 0
        for state, name in MOTORS.items():
            asset_id = known.get(name) or store.add_asset(db, name, "Laboratory test bench", 3, "B")
            for load in ("NL", "ML", "FL"):
                for path in sorted((folder / f"{state}{load}").glob("*.jpg")):
                    image = path.relative_to(store.DATA_DIR.resolve())
                    if str(image) in done:
                        continue
                    r = service.analyse(path.read_bytes(), load=load, insulation_class="B")
                    store.add_inspection(db, asset_id, r["captured_at"], load, "given", image, path.name,
                                         r["measured"], r["assessment"])
                    added += 1
    print(f"Added {added} inspections.")


if __name__ == "__main__":
    main()
