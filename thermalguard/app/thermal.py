"""Find the motor in a temperature map and detect hotspots on it.

The hottest thing in a motor photo is often not the motor. In the FLIR dataset
the wheel on the shaft end reaches 285 deg C while the motor body stays near 45.
So the frame is split first:

    body      the motor housing
    external  regions outside the housing that are much hotter than it
              (wheel, coupling or brake drum on the shaft end)
    hotspot   a compact region ON the housing that is hotter than its surroundings
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

MIN_CONTRAST_C = 1.5       # motor must be this much warmer than the background
MIN_BODY_FRACTION = 0.04   # of the frame
EXTERNAL_STEP_C = 6.0      # step above the housing that marks another heat source
HOTSPOT_STEP_C = 5.0       # rise over the surrounding housing. Healthy motors in the
                           # dataset show a normal warm fin band of up to 4.8 deg C.
HOTSPOT_MIN_FRACTION = 0.004  # of the housing area


@dataclass
class Region:
    mask: np.ndarray
    peak_c: float
    peak_xy: tuple[int, int]
    mean_c: float
    rise_c: float            # above the local housing (hotspot) or ambient (external)
    area_fraction: float     # of the housing area

    def box(self):
        ys, xs = np.nonzero(self.mask)
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


@dataclass
class ThermalAnalysis:
    ambient_c: float
    body: np.ndarray | None = None
    external: list[Region] = field(default_factory=list)
    hotspots: list[Region] = field(default_factory=list)
    note: str = ""

    @property
    def found(self):
        return self.body is not None


def _components(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(labels == i, int(stats[i][4])) for i in range(1, count)]


def _open(mask, size):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)


def _dilate(mask, size):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _fill_holes(mask):
    """A hotspot in the middle of the housing is a hole; the wheel is not."""
    out = mask.copy()
    outside = np.pad(~mask, 1, constant_values=True)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8), connectivity=4)
    for i in range(1, count):
        if i != labels[0, 0] and stats[i][4] < 0.1 * mask.sum():
            out |= (labels == i)[1:-1, 1:-1]
    return out


def _hull(mask):
    points = cv2.findNonZero(mask.astype(np.uint8))
    out = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(points), 1)
    return out.astype(bool)


def ambient(temps):
    """Background level: the most common temperature in the cooler half."""
    cool = temps[temps <= np.percentile(temps, 60)]
    counts, edges = np.histogram(cool, bins=np.arange(cool.min(), cool.max() + 0.5, 0.25))
    if len(counts) == 0:
        return float(np.median(cool))
    counts = np.convolve(counts, np.ones(3), "same")
    k = int(counts.argmax())
    return float((edges[k] + edges[k + 1]) / 2)


def _find_body(smooth, amb):
    h, w = smooth.shape
    size = max(9, round(h * 0.17)) | 1        # wider than a shaft, narrower than a motor
    # Otsu on a clipped map: the clip stops a 200-degree wheel hiding a 40-degree motor.
    clipped = np.clip(smooth - amb, 0, 20)
    level, _ = cv2.threshold((clipped * 12.75).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
    warm = clipped > max(MIN_CONTRAST_C, level / 12.75)

    core = _open(warm, size)
    pieces = [m for m, area in _components(core) if area >= MIN_BODY_FRACTION * h * w]
    if not pieces:
        return None, warm
    # Remove regions far hotter than the coolest large piece, then keep the biggest.
    base = min(float(np.percentile(smooth[m], 40)) for m in pieces)
    hot = smooth > base + max(EXTERNAL_STEP_C, 0.5 * (base - amb))
    housing = _open(_fill_holes(warm & ~_dilate(hot & warm, 3)), size)
    pieces = sorted(_components(housing), key=lambda c: -c[1])
    for mask, area in pieces:
        if area < MIN_BODY_FRACTION * h * w:
            break
        # A person or pipe entering the picture runs off the top or the sides.
        cut = mask[0].sum() + mask[:, 0].sum() + mask[:, -1].sum()
        if cut <= 0.1 * np.sqrt(area):
            return mask, warm
    return None, warm


def analyse(temps) -> ThermalAnalysis:
    temps = np.asarray(temps, np.float32)
    h, w = temps.shape
    smooth = cv2.GaussianBlur(temps, (0, 0), 1.0)
    amb = ambient(smooth)
    result = ThermalAnalysis(amb)

    body, warm = _find_body(smooth, amb)
    if body is None:
        result.note = "No motor stands out from the background; it may be cold or out of frame."
        return result

    level = float(np.median(temps[body]))
    hull = _hull(body)
    hot = (smooth > level + EXTERNAL_STEP_C) & warm
    body_area = int(body.sum())

    outside = []
    for mask, area in _components(hot):
        if (mask & hull).sum() > 0.7 * area and area < 0.4 * body_area:
            body = body | mask                   # on the housing: searched below
        else:
            outside.append((mask, area))
    # Close the notch a strong hotspot leaves in the housing outline.
    filled = _hull(body)
    for mask, _ in outside:
        filled &= ~_dilate(mask, 5)
    body = body | (filled & warm)
    for mask, area in outside:
        if area < 0.02 * body_area:
            continue
        peak = np.unravel_index(np.where(mask, temps, -np.inf).argmax(), temps.shape)
        result.external.append(Region(mask, float(temps[peak]), (int(peak[1]), int(peak[0])),
                                      float(temps[mask].mean()), float(temps[peak] - amb),
                                      area / body_area))
    result.external.sort(key=lambda r: -r.peak_c)
    result.body = body

    # Keep clear of heat bleeding in from an external source and of the outline.
    keep_out = np.zeros_like(body)
    for region in result.external:
        if region.peak_c > level + EXTERNAL_STEP_C:
            keep_out |= region.mask
    search = body & ~_dilate(keep_out, max(7, round(h * 0.09)) | 1)
    search = cv2.erode(search.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if search.sum() < 50:
        return result

    # Local background = masked wide blur, so a housing that is simply warm all
    # over, or warmer towards one end, is not called a hotspot. Repeated without
    # the pixels already found hot, or a strong hotspot would hide itself.
    sigma = h * 0.13
    usable = search.copy()
    for _ in range(4):
        weight = cv2.GaussianBlur(usable.astype(np.float32), (0, 0), sigma)
        local = cv2.GaussianBlur(np.where(usable, smooth, 0).astype(np.float32), (0, 0), sigma)
        excess = np.where(search, smooth - local / np.maximum(weight, 1e-3), 0)
        centre = np.median(excess[usable])
        noise = 1.4826 * float(np.median(np.abs(excess[usable] - centre)))
        limit = max(HOTSPOT_STEP_C, 3.0 * noise)
        remaining = search & ~_dilate(excess > 0.5 * limit, 5)
        if remaining.sum() < 0.3 * search.sum():
            break
        usable = remaining

    for mask, area in _components(excess > 0.5 * limit):
        if excess[mask].max() < limit or area < max(4, HOTSPOT_MIN_FRACTION * body_area):
            continue
        ring = _dilate(mask, 9) & search & ~_dilate(mask, 3)
        around = float(np.median(temps[ring])) if ring.sum() >= 8 else level
        peak = np.unravel_index(np.where(mask, smooth, -np.inf).argmax(), smooth.shape)
        peak_c = float(smooth[peak])
        if peak_c - around < HOTSPOT_STEP_C:
            continue
        # Heat that carries on past the outline belongs to something behind or
        # below the motor, such as a base plate lit up by a hot wheel.
        blob = next(m for m, _ in _components(smooth > around + 0.5 * (peak_c - around)) if m[peak])
        if (blob & ~body).sum() > 0.25 * blob.sum():
            continue
        result.hotspots.append(Region(mask, peak_c, (int(peak[1]), int(peak[0])),
                                      float(temps[mask].mean()), peak_c - around, area / body_area))
    result.hotspots.sort(key=lambda r: -r.rise_c)
    return result


def features(temps, analysis) -> dict:
    """Numbers stored with each inspection and used for scoring and trends."""
    amb = analysis.ambient_c
    out = {"ambient_c": amb, "frame_max_c": float(np.max(temps)), "motor_found": analysis.found}
    if not analysis.found:
        return out
    # Leave out the strip that glows from a hot wheel next to the housing.
    area = analysis.body.copy()
    for region in analysis.external:
        area &= ~_dilate(region.mask, max(7, round(temps.shape[0] * 0.09)) | 1)
    if area.sum() < 0.5 * analysis.body.sum():
        area = analysis.body
    values = temps[area]
    ys, xs = np.nonzero(area)
    left, right = np.percentile(xs, [25, 75])
    out.update(
        body_mean_c=float(values.mean()),
        body_p95_c=float(np.percentile(values, 95)),
        body_max_c=float(np.percentile(values, 99.5)),
        body_rise_c=float(np.median(values) - amb),
        body_spread_c=float(np.percentile(values, 95) - np.percentile(values, 50)),
        end_to_end_c=float(values[xs >= right].mean() - values[xs <= left].mean()),
        body_area_fraction=float(analysis.body.mean()),
        hotspot_count=len(analysis.hotspots),
        hotspot_rise_c=float(analysis.hotspots[0].rise_c) if analysis.hotspots else 0.0,
        hotspot_peak_c=float(analysis.hotspots[0].peak_c) if analysis.hotspots else None,
        external_peak_c=float(analysis.external[0].peak_c) if analysis.external else None,
        external_rise_c=float(analysis.external[0].rise_c) if analysis.external else 0.0,
    )
    return out


def shapes(analysis):
    """Outlines in pixel coordinates, small enough to store with an inspection."""
    def outline(mask):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        largest = max(contours, key=cv2.contourArea)
        return cv2.approxPolyDP(largest, 0.7, True)[:, 0].tolist()

    region = lambda r: {"outline": outline(r.mask), "xy": list(r.peak_xy), "peak_c": round(r.peak_c, 1)}
    return {"body": outline(analysis.body) if analysis.found else None,
            "external": [region(r) for r in analysis.external if r.area_fraction >= 0.05],
            "hotspots": [region(r) for r in analysis.hotspots]}
