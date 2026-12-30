# ThermalGuard AI

Condition monitoring for induction motors from thermal photos. It reads the real
temperatures stored in FLIR photos, finds hotspots, rates severity and health,
compares photos over time, and lists which motor needs attention first.

## Run it

Needs Python 3.10 to 3.12.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8000. The fault classifier loads in the background for about
20 seconds after a start. FLIR photos work at once.

To load the FLIR dataset as two motors, put its six folders (`HNL`, `HML`, `HFL`,
`CNL`, `CML`, `CFL`) in `data/flir` and run:

```bash
.venv/bin/python scripts/import_dataset.py
```

Tests: `.venv/bin/python -m pytest`

## What it does

| Feature | How it works |
|---|---|
| Temperatures | Decodes the raw sensor data in the FLIR JPEG, 160 x 120 readings per photo |
| Hotspots | Areas of the housing at least 5 °C above their surroundings |
| Severity | Normal, Minor, Moderate, Serious or Critical, from the excess over a healthy motor at the same load (bands follow ANSI/NETA MTS table 100.18), the hotspots, and the insulation class limit |
| Health score | 0 to 100, from the same findings |
| Comparison | Aligns two photos, removes the room temperature, shows the difference |
| Progression | Separates warming up within one run from a trend over days |
| Priority | P1 to P4 from severity, criticality and trend |
| Fault class | For colour images without temperatures: the two-stage EfficientNet model with Grad-CAM. Images unlike its training data are refused |

Limits and thresholds are in `config/thresholds.json`.

## Data

* **FLIR photos** (488, healthy and corroded bearing at three loads):
  https://data.mendeley.com/datasets/pymtdhfzbj/2
* **Winding fault images** used to train the classifier (369, in `data/raw`):
  https://data.mendeley.com/datasets/m4sbt8hbvk

## Results on the FLIR dataset

`scripts/build_reference.py` learns the healthy range from part of motor H and writes
`docs/evaluation.json`. Photos flagged Moderate or worse:

| Motor and load | Flagged |
|---|---|
| Healthy bearing, photos not used for the reference | 0 of 139 |
| Corroded bearing, medium load | 73 of 79 |
| Corroded bearing, full load | 49 of 49 |
| Corroded bearing, no load | 0 of 76 |

Decoded temperatures differ from the number printed on each photo by 0.15 °C (median).

## Limits

* The dataset has two motors, photographed on one day. The results show that these two
  can be told apart, not that the method works on any motor.
* The corroded bearing does not show at no load. Take photos under load.
* Some of the shaft-end heat may come from the loading wheel, not the bearing.
* Each run lasts minutes, so the dataset cannot show long-term wear. That logic is
  tested with made-up readings only.
* No photo in the dataset has a hotspot on the housing. Detection was checked by adding
  artificial ones: about 97% found at +10 °C, under half at +6 °C.
* The estimated load often confuses medium and full. Enter the real load when known.
* An image classifier trained on this dataset is misleading: it reaches 97 to 100%
  for the bearing from the background alone, with the motor blanked out.
* Scores are rules, not a validated prediction of failure.

## Retrain the classifier

```bash
.venv/bin/python scripts/train_fault_models.py data/raw
```

Takes about a minute. The models in use were made this way.
A new run writes to `models/new` and leaves them untouched. The original project's models are in
`models/previous`; to go back, copy its five files into `models`.
Results on the 368 distinct images, always on images the model had not seen
(`docs/classifier_evaluation.json`):

| Test | Accuracy | Faults called healthy | Healthy called faulty |
|---|---|---|---|
| 5-fold cross-validation | 98.9% | 0 of 343 | 3 of 25 |
| Trained on earlier photos, tested on later ones | 98.2% | 0 of 102 | 1 of 7 |
| Motor blanked out, background only | 88.0% | 2 of 343 | 2 of 25 |

The last row is a warning: every class was photographed in its own session on one motor,
so much of the accuracy comes from recognising the session. Expect much less elsewhere.
`scripts/prepare_dataset.ipynb` is the original notebook with its paths and cell order fixed.
