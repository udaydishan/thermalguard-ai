"""Read real temperatures (deg C) from FLIR radiometric JPEGs.

FLIR cameras embed the raw 16-bit sensor frame and the calibration constants in
APP1 segments. Raw values become temperatures through the Planck relation:

    T = B / ln(R1 / (R2 * (S + O)) + F) - 273.15

Atmospheric absorption is ignored: at the ~1 m working distance stored in these
files it is far below the camera's own accuracy (about +/-3 deg C).
"""
import io
import struct
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from PIL import Image

KELVIN = 273.15


@dataclass
class ThermalFrame:
    temps: np.ndarray            # HxW, deg C
    emissivity: float
    reflected_c: float
    camera: str
    captured_at: datetime | None
    spot_xy: tuple[int, int]     # crosshair position chosen on the camera

    @property
    def spot_c(self) -> float:
        x, y = self.spot_xy
        return float(self.temps[y - 1:y + 2, x - 1:x + 2].mean())


class NotRadiometric(ValueError):
    """The image has no embedded temperature data."""


def _fff_block(data: bytes) -> bytes:
    if data[:2] != b"\xff\xd8":
        raise NotRadiometric("not a JPEG")
    parts, i = {}, 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        size = struct.unpack(">H", data[i + 2:i + 4])[0]
        body = data[i + 4:i + 2 + size]
        if marker == 0xE1 and body[:5] == b"FLIR\0" and len(body) > 8:
            parts[body[6]] = body[8:]
        if marker == 0xDA:
            break
        i += 2 + size
    block = b"".join(parts[k] for k in sorted(parts))
    if block[:4] != b"FFF\0":
        raise NotRadiometric("no FLIR temperature data in this image")
    return block


def _records(block: bytes) -> dict[int, bytes]:
    endian = ">" if struct.unpack(">I", block[20:24])[0] < 1000 else "<"
    offset, count = struct.unpack(endian + "II", block[24:32])
    out = {}
    for k in range(count):
        entry = block[offset + 32 * k: offset + 32 * (k + 1)]
        if len(entry) < 32:
            break
        kind, _, _, _, start, length = struct.unpack(endian + "HHIIII", entry[:20])
        if kind and kind not in out:
            out[kind] = block[start:start + length]
    return out


def _captured_at(data: bytes):
    try:
        exif = Image.open(io.BytesIO(data)).getexif()
        text = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        return datetime.strptime(str(text)[:19], "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None


def read_frame(data: bytes) -> ThermalFrame:
    try:
        records = _records(_fff_block(data))
        cam, raw_record = records[0x20], records[0x01]
        value = lambda at: struct.unpack("<f", cam[at:at + 4])[0]
        emissivity, reflected = value(0x20), value(0x28)
        r1, b, f = value(0x58), value(0x5C), value(0x60)
        o = struct.unpack("<i", cam[0x308:0x30C])[0]
        r2 = value(0x30C)

        body = raw_record[32:]
        if body[:4] == b"\x89PNG":
            raw = np.array(Image.open(io.BytesIO(body))).astype(np.uint16)
            raw = raw.byteswap()     # FLIR stores the PNG samples little-endian
        else:
            w, h = struct.unpack("<HH", raw_record[2:6])
            raw = np.frombuffer(body, "<u2", count=w * h).reshape(h, w)
    except NotRadiometric:
        raise
    except Exception as exc:
        raise NotRadiometric(f"could not decode the temperature data: {exc}") from exc

    planck = lambda kelvin: r1 / (r2 * (np.exp(b / kelvin) - f)) - o
    emissivity = emissivity if 0 < emissivity <= 1 else 0.95
    signal = (raw.astype(np.float64) - (1 - emissivity) * planck(reflected)) / emissivity
    with np.errstate(all="ignore"):
        temps = b / np.log(r1 / (r2 * (signal + o)) + f) - KELVIN
    if not np.isfinite(temps).all() or temps.min() < -60 or temps.max() > 700:
        raise NotRadiometric("the embedded temperature data is outside the valid range")

    h, w = temps.shape
    spot = (w // 2, h // 2)
    meter = records.get(0x21, b"")
    if len(meter) >= 52:             # first measurement marker = spot meter
        x, y = struct.unpack("<HH", meter[48:52])
        if 0 < x < w - 1 and 0 < y < h - 1:
            spot = (x, y)
    model = cam[0xD4:0xF4].split(b"\0")[0].decode("ascii", "replace")
    return ThermalFrame(temps, float(emissivity), float(reflected - KELVIN),
                        model, _captured_at(data), spot)
