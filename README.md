# ThermalGuard AI

Condition monitoring for induction motors from thermal photos. It reads real temperatures from FLIR images, finds hotspots, rates fault severity, scores equipment health from 0 to 100, compares photos over time and ranks machines by maintenance priority. Colour images without temperatures go to a winding-fault classifier with Grad-CAM.

## Start the app

You need **Python 3.11** (3.10 and 3.12 also work). The first start installs about 2 GB of packages.

- **Mac:** `bash "Start ThermalGuard.command"`
- **Windows:** double-click `Start ThermalGuard (Windows).bat`

The app opens at http://localhost:8000.

## Contents

| Folder | Contents |
|---|---|
| [`thermalguard`](thermalguard) | The app, trained models, datasets, scripts and tests. Its [README](thermalguard/README.md) has the method, results and limits. |
| [`original project`](original%20project) | The first version: source code, models and design notes |

## Datasets

Both are licensed CC BY 4.0. The photos are unchanged.

- V. V. Kulkarni, M. Kundu and J. B. Simha, *Induction Motor-Thermal Images*, Mendeley Data, v2, 2026, https://doi.org/10.17632/pymtdhfzbj.2 (`thermalguard/data/flir`)
- M. Najafi, Y. Baleghi and S. M. Mirimani, *Thermal image of equipment (Induction Motor)*, Mendeley Data, v3, 2023, https://doi.org/10.17632/m4sbt8hbvk.3 (`thermalguard/data/raw`)

The data covers only a few motors, so treat results as guidance, not a diagnosis.
