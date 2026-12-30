"""Server-side pictures: temperature map, overlay and comparison map."""
import io

import cv2
import numpy as np

SCALE = 4
BODY, HOTSPOT, EXTERNAL = (255, 220, 60), (60, 60, 255), (40, 160, 255)   # BGR


def _png(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("could not encode the image")
    return data.tobytes()


def _big(array, interpolation=cv2.INTER_CUBIC):
    return cv2.resize(array, None, fx=SCALE, fy=SCALE, interpolation=interpolation)


def _label(image, text, x, y, colour):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x = int(np.clip(x, 2, image.shape[1] - w - 8))
    y = int(np.clip(y, h + 8, image.shape[0] - 6))
    cv2.rectangle(image, (x - 3, y - h - 5), (x + w + 4, y + 5), (20, 16, 12), -1)
    cv2.rectangle(image, (x - 3, y - h - 5), (x + w + 4, y + 5), colour, 1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def overlay(temps, analysis):
    """Temperature map scaled to the motor, with outlines. The wheel may
    saturate: its own temperature is written on it."""
    top = analysis.ambient_c + 15
    if analysis.found:
        top = max(top, float(np.percentile(temps[analysis.body], 99.5)) + 3)
    low = analysis.ambient_c - 2
    grey = (np.clip((temps - low) / (top - low), 0, 1) * 255).astype(np.uint8)
    image = cv2.applyColorMap(_big(grey), cv2.COLORMAP_INFERNO)

    def outline(mask, colour, thickness=2):
        big = _big(mask.astype(np.uint8) * 255, cv2.INTER_LINEAR)
        contours, _ = cv2.findContours((big > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(image, contours, -1, colour, thickness, cv2.LINE_AA)

    if analysis.found:
        outline(analysis.body, BODY)
        ys, xs = np.nonzero(analysis.body)
        _label(image, f"Motor {np.median(temps[analysis.body]):.1f} C", xs.min() * SCALE, ys.max() * SCALE + 18, BODY)
    for region in analysis.external:
        outline(region.mask, EXTERNAL)
        x0, y0, *_ = region.box()
        _label(image, f"Shaft end {region.peak_c:.0f} C", x0 * SCALE - 20, y0 * SCALE - 6, EXTERNAL)
    for region in analysis.hotspots:
        outline(region.mask, HOTSPOT)
        x, y = region.peak_xy
        cv2.drawMarker(image, (x * SCALE, y * SCALE), (255, 255, 255), cv2.MARKER_CROSS, 12, 2)
        _label(image, f"Hotspot {region.peak_c:.1f} C", x * SCALE - 60, y * SCALE - 16, HOTSPOT)
    return _png(image)


def change_map(result, limit=None):
    """Blue = cooler, grey = same, red = hotter. Only the motor is coloured."""
    delta, body = result["delta"], result["body"]
    limit = limit or max(3.0, float(np.nanpercentile(np.abs(np.where(body, delta, np.nan)), 98)))
    t = np.clip(np.nan_to_num(delta) / limit, -1, 1)[..., None]
    mid, hot, cold = (np.array(c, np.float32) for c in ((58, 56, 56), (72, 73, 227), (214, 120, 42)))
    colour = np.where(t > 0, mid + t * (hot - mid), mid - t * (cold - mid))
    colour = np.where(body[..., None], colour, np.array((26, 18, 12), np.float32))
    return _png(_big(colour.astype(np.uint8), cv2.INTER_LINEAR)), limit
