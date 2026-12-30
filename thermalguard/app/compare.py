"""Compare two inspections: align the frames, then subtract temperatures."""
import cv2
import numpy as np

from app import thermal


def align(moving, moving_body, fixed, fixed_body):
    """Shift `moving` so its motor sits on the motor in `fixed` (hand-held camera)."""
    centre = lambda m: np.array([np.median(axis) for axis in np.nonzero(m)[::-1]], np.float32)
    shift = centre(moving_body) - centre(fixed_body)
    warp = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], np.float32)

    def scaled(t, body):
        amb, level = thermal.ambient(t), np.median(t[body])
        return np.clip((t - amb) / max(level - amb, 1), 0, 1.5).astype(np.float32)

    try:
        _, refined = cv2.findTransformECC(scaled(fixed, fixed_body), scaled(moving, moving_body), warp.copy(),
                                          cv2.MOTION_TRANSLATION, (3, 60, 1e-4), None, 5)
        if np.abs(refined - warp).max() < 12:
            warp = refined
    except cv2.error:
        pass                                     # keep the centre-based shift
    h, w = fixed.shape
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    moved = cv2.warpAffine(moving.astype(np.float32), warp, (w, h), flags=flags, borderValue=float("nan"))
    body = cv2.warpAffine(moving_body.astype(np.uint8), warp, (w, h),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).astype(bool)
    return moved, body, warp


def difference(before, after):
    """Both are temperature maps. Ambient is removed so a warmer room is not a fault."""
    a, b = thermal.analyse(before), thermal.analyse(after)
    if not (a.found and b.found):
        return None
    moved, moved_body, warp = align(before, a.body, after, b.body)
    delta = (after - b.ambient_c) - (moved - a.ambient_c)
    both = b.body & moved_body & np.isfinite(delta)
    overlap = both.sum() / (b.body | moved_body).sum()
    # Stay clear of the outline and of a hot wheel: there, one pixel of camera
    # movement compares motor with background and looks like a large change.
    for region in b.external:
        both &= ~thermal._dilate(region.mask, 11)
    for region in a.external:
        shifted = cv2.warpAffine(region.mask.astype(np.uint8), warp, both.shape[::-1],
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        both &= ~thermal._dilate(shifted.astype(bool), 11)
    both = cv2.erode(both.astype(np.uint8), np.ones((7, 7), np.uint8), borderValue=0).astype(bool)
    if both.sum() < 50:
        return None
    weight = cv2.GaussianBlur(both.astype(np.float32), (0, 0), 1.2)
    smooth = cv2.GaussianBlur(np.where(both, delta, 0).astype(np.float32), (0, 0), 1.2) / np.maximum(weight, 1e-3)
    peak = np.unravel_index(np.where(both, smooth, -np.inf).argmax(), smooth.shape)
    return {"delta": smooth, "body": both, "overlap": float(overlap),
            "housing_change_c": float(np.median(delta[both])),
            "largest_rise_c": float(smooth[peak]), "largest_rise_xy": [int(peak[1]), int(peak[0])]}
