"""Turn measurements into severity, a health score, a trend and a priority.

Everything here is a documented rule on measured temperatures, so each result
can be traced to a number. It is not a learned or validated failure predictor.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, theilslopes

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG = json.loads((BASE_DIR / "config" / "thresholds.json").read_text())
REFERENCE_PATH = BASE_DIR / "config" / "healthy_reference.json"

LEVELS = ["Normal", "Minor", "Moderate", "Serious", "Critical"]
LOADS = {"NL": "No load", "ML": "Medium load", "FL": "Full load"}


@lru_cache(maxsize=1)
def healthy_reference() -> dict:
    return json.loads(REFERENCE_PATH.read_text()) if REFERENCE_PATH.exists() else {}


def difference_level(excess_c: float) -> int:
    band = CONFIG["similar_component_c"]
    if excess_c > band["major"]:
        return 4
    if excess_c >= band["probable"]:
        return 2
    if excess_c >= band["possible"]:
        return 1
    return 0


def _penalty(excess_c: float) -> float:
    table = CONFIG["health_penalty"]
    return float(np.interp(excess_c, table["excess_c"], table["points"]))


def surface_limit(insulation_class: str | None) -> float:
    limits = CONFIG["insulation_limit_c"]
    chosen = limits.get(insulation_class or "", limits[CONFIG["default_insulation_class"]])
    return chosen - CONFIG["winding_to_surface_c"]


def assess(measured: dict, load: str | None, insulation_class: str | None = None,
           reference: dict | None = None) -> dict:
    """Severity findings and health score for one inspection."""
    if not measured.get("motor_found"):
        return {"rated": False, "score": None, "status": "Not rated", "level": 0,
                "severity": "Not rated", "findings": [],
                "reason": "The motor could not be separated from the background."}

    reference = (healthy_reference() if reference is None else reference).get(load or "")
    findings = []

    rise = measured.get("hotspot_rise_c") or 0
    if rise > 0:
        findings.append({
            "name": "Hotspot on the housing", "level": difference_level(rise), "penalty": _penalty(rise),
            "value_c": measured["hotspot_peak_c"], "excess_c": rise,
            "detail": f"{measured['hotspot_peak_c']:.1f} °C, {rise:.1f} °C above the housing around it."})

    if reference:
        for key, name, what in (
            ("body_rise_c", "Housing temperature", "housing"),
            ("external_rise_c", "Shaft-end temperature", "shaft end"),
        ):
            usual = reference[key]["p95"]
            excess = max(0.0, (measured.get(key) or 0) - usual)
            findings.append({
                "name": name, "level": difference_level(excess), "penalty": _penalty(excess),
                "value_c": measured["ambient_c"] + (measured.get(key) or 0), "excess_c": excess,
                "detail": (f"The {what} is {excess:.1f} °C above the healthy range for this load."
                           if excess >= 1 else f"The {what} is within the healthy range for this load.")})

    limit = surface_limit(insulation_class)
    share = measured["body_max_c"] / limit
    level = 4 if share >= 1 else 3 if share >= 0.9 else 2 if share >= 0.75 else 0
    findings.append({
        "name": "Insulation temperature margin", "level": level,
        "penalty": float(np.interp(share, [0.6, 0.75, 0.9, 1.0], [0, 18, 45, 65])),
        "value_c": measured["body_max_c"], "excess_c": max(0.0, measured["body_max_c"] - limit),
        "detail": f"Hottest housing point {measured['body_max_c']:.1f} °C against a {limit:.0f} °C surface guide limit."})

    score = 100.0
    for item in findings:
        score *= 1 - item["penalty"] / 100
    findings.sort(key=lambda f: (-f["level"], -f["penalty"]))
    worst = findings[0]
    score = round(score)
    status = next(name for name, floor in CONFIG["status_bands"].items() if score >= floor)
    return {"rated": True, "score": score, "status": status, "level": worst["level"],
            "severity": LEVELS[worst["level"]], "findings": findings,
            "reason": worst["detail"] if worst["level"] else "All measured temperatures are in the healthy range.",
            "compared_with_healthy": bool(reference)}


# ---------------------------------------------------------------- progression

RUN_GAP_H = 0.5


def _trend(hours, values):
    slope, _, low, high = theilslopes(values, hours)
    p = kendalltau(hours, values).pvalue
    return float(slope), float(low), float(high), (1.0 if np.isnan(p) else float(p))


def progression(inspections: list[dict], insulation_class: str | None = None) -> dict:
    """Trend for one asset. `inspections` are oldest first.

    With three or more separate days at the same load, daily medians show slow
    deterioration. Otherwise only the latest run is described, and heating up
    during a run is reported as that, never as a developing fault.
    """
    usable = [i for i in inspections if i["measured"].get("motor_found")]
    if len(usable) < 3:
        return {"state": "Not enough data", "kind": None,
                "message": "At least three rated inspections are needed for a trend."}

    load = usable[-1]["load"]
    same = [i for i in usable if i["load"] == load]
    days = {}
    for i in same:
        days.setdefault(i["captured_at"].date(), []).append(i)

    def level_of(item):
        m = item["measured"]
        return max(m["body_rise_c"], m.get("external_rise_c") or 0)

    if len(days) >= 3:
        kind, unit, per = "long_term", "day", 24.0
        points = [(np.mean([i["captured_at"].timestamp() for i in d]) / 3600,
                   float(np.median([level_of(i) for i in d])),
                   float(np.median([i["measured"]["body_max_c"] for i in d]))) for d in days.values()]
        needed = 3
    else:
        kind, unit, per = "within_run", "minute", 1 / 60
        run = [same[-1]]
        for i in reversed(same[:-1]):
            if (run[-1]["captured_at"] - i["captured_at"]).total_seconds() / 3600 > RUN_GAP_H:
                break
            run.append(i)
        points = [(i["captured_at"].timestamp() / 3600, level_of(i), i["measured"]["body_max_c"])
                  for i in reversed(run)]
        needed = 5
    hours, rises, surface = map(np.array, zip(*points))
    if len(points) < needed or np.ptp(hours) == 0:
        return {"state": "Not enough data", "kind": kind, "load": load, "points": len(points),
                "message": "Too few inspections at this load to describe a trend."}

    slope, low, high, p = _trend(hours, rises)
    change = slope * np.ptp(hours)
    # Three to five days cannot reach p < 0.05 with a rank test; ask that the
    # whole confidence interval has one sign instead.
    clear = (p < 0.05 or (kind == "long_term" and low * high > 0)) and abs(change) >= 2
    state = "Stable" if not clear else "Rising" if slope > 0 else "Falling"

    out = {"state": state, "kind": kind, "load": load, "points": len(points),
           "slope_c": slope * per, "unit": unit, "change_c": float(change)}
    if state == "Stable":
        out["message"] = f"No clear change across {len(points)} points at {LOADS.get(load, 'this load').lower()}."
    elif kind == "within_run":
        out["message"] = (f"{'Heating' if slope > 0 else 'Cooling'} during the latest run "
                          f"({change:+.1f} °C). A run this short cannot show long-term deterioration.")
    else:
        out["message"] = f"{state} by {abs(slope * per):.2f} °C per day at the same load."
        surface_slope = _trend(hours, surface)[0]
        margin = surface_limit(insulation_class) - surface[-1]
        if surface_slope > 0 and margin > 0:
            days_left = margin / surface_slope / 24
            if days_left < 3 * np.ptp(hours) / 24:      # do not extrapolate far past the data
                out["days_to_limit"] = round(days_left)
    return out


# ------------------------------------------------------------- prioritisation

ACTIONS = {
    1: ("P1", "Act now", "Stop or unload if safe, then inspect the bearing, coupling and load.", 0),
    2: ("P2", "Within 7 days", "Schedule an inspection and repeat the thermal image at the same load.", 7),
    3: ("P3", "Next planned stop", "Check lubrication, alignment and cooling at the next stop.", 30),
    4: ("P4", "Routine", "Keep to the normal inspection interval.", 90),
}


def condition_now(inspections: list[dict]) -> dict:
    """Median of the last five rated photos of the latest run, so that one odd
    frame does not decide the condition of a machine."""
    # A fault found by the image classifier counts until a newer classified photo
    # clears it: a surface temperature cannot rule out shorted turns.
    classified = [i["classification"] for i in inspections if i.get("classification")]
    fault = classified[-1] if classified and classified[-1]["level"] and classified[-1]["confidence"] >= 0.5 else None
    rated = [i for i in inspections if i["assessment"]["rated"]]
    if not rated:
        if fault:
            return {"score": None, "level": fault["level"], "status": "Fault class", "severity": LEVELS[fault["level"]],
                    "latest": inspections[-1], "reason": fault["reason"], "classified": True}
        return {"score": None, "level": 0, "status": "Not rated", "latest": None}
    last = rated[-1]
    recent = [i for i in rated if i["load"] == last["load"]
              and (last["captured_at"] - i["captured_at"]).total_seconds() < 3600 * RUN_GAP_H][-5:]
    score = int(np.median([i["assessment"]["score"] for i in recent]))
    level = int(np.median([i["assessment"]["level"] for i in recent]))
    status = next(name for name, floor in CONFIG["status_bands"].items() if score >= floor)
    if fault and fault["level"] >= level:
        return {"score": score, "level": fault["level"], "status": status, "severity": LEVELS[fault["level"]],
                "latest": last, "reason": fault["reason"], "classified": True}
    typical = min(recent[::-1], key=lambda i: abs(i["assessment"]["score"] - score))
    return {"score": score, "level": level, "status": status, "severity": LEVELS[level],
            "latest": last, "reason": typical["assessment"]["reason"]}


def prioritise(assets: list[dict]) -> list[dict]:
    """`assets` carry criticality (1-5), condition and progression."""
    rows = []
    for asset in assets:
        now, trend = asset["condition"], asset["progression"]
        if now["score"] is None and not now["level"]:
            rows.append({**asset, "risk": None, "priority": "–", "due": "Inspect first",
                         "action": "No rated thermal image yet.", "why": [], "due_days": None})
            continue
        worsening = trend.get("kind") == "long_term" and trend["state"] == "Rising"
        urgency = {0: 4, 1: 4, 2: 3, 3: 2, 4: 1}[now["level"]]
        why = [now["reason"]]
        if now["level"] and asset["criticality"] >= 4 and urgency > 2:
            urgency -= 1
            why.append("Raised one step: high-criticality equipment.")
        if worsening and urgency > 1:
            urgency -= 1
            why.append("Raised one step: temperature is rising over several days.")
        # Without a score, or with a worse fault class, the level sets the risk.
        shortfall = max(100 - now["score"] if now["score"] is not None else 0, 20 * now["level"] if now.get("classified") else 0)
        risk = shortfall * (0.5 + asset["criticality"] / 10) * (1.2 if worsening else 1)
        code, due, action, due_days = ACTIONS[urgency]
        if now.get("classified"):
            action = "Confirm the fault with a winding resistance or surge test."
        rows.append({**asset, "risk": round(min(100, risk)), "priority": code, "due": due,
                     "due_days": due_days, "action": action, "why": why})
    return sorted(rows, key=lambda r: (r["priority"] == "–", r["priority"], -(r["risk"] or 0)))
