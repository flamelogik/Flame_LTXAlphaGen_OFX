"""Exports a headless run's mattes (ltxag-run, cli/CLAUDE.md). Run by the CLI after job.py, under job.py's
python, numpy only (no OpenCV):

  python -I -B cli_export.py <spec.json>

spec: cache_root, keys[] (one per frame, full-size LTXM mattes job.py wrote, ROI already pasted back; "" = black),
width, height, input (the caller's LTXA file), limit (Multiply Result by ROI: x the input's alpha, as the
plugin does at render), first (plate frame number of frame 0), out_dir, name, format png16|exr|matte.
Writes <out_dir>/<name>.<frame:04d>.<png|exr|matte>; the last stdout line is
{"empty_frames": [plate frame numbers whose matte max < 0.05], "files": n}.
Formats: png16 = 16-bit greyscale PNG; exr = OpenEXR, one half channel "A", uncompressed scanlines;
matte = the cache's own file (b"LTXM" header + H*W float16, rows top-down; ltxag_worker/transport.py).
"""

from __future__ import annotations

import json
import os
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from ltxag_worker import cache, transport  # noqa: E402

EMPTY_MAX = 0.05  # a frame whose matte never exceeds this counts as empty (the ROI threshold, roi.h)
EXT = {"png16": "png", "exr": "exr", "matte": "matte"}


def read_matte(root: str, key: str, w: int, h: int) -> np.ndarray:
    with open(cache.matte_path(root, key), "rb") as f:
        magic, version, mw, mh, n, c = transport.HEADER.unpack(f.read(transport.HEADER.size))
        if magic != transport.OUT_MAGIC or (mw, mh, n, c) != (w, h, 1, 1):
            raise ValueError(f"bad matte {key}: {magic!r} {mw}x{mh}x{n}x{c}")
        return np.fromfile(f, dtype="<f2", count=w * h).reshape(h, w).astype(np.float32)


def png16(path: str, matte: np.ndarray) -> None:
    h, w = matte.shape
    px = np.round(np.clip(matte, 0.0, 1.0) * 65535.0).astype(">u2")
    raw = np.zeros((h, 1 + 2 * w), np.uint8)  # filter byte 0 (None) per row
    raw[:, 1:] = px.view(np.uint8).reshape(h, 2 * w)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)  # 16-bit, greyscale, deflate, filter 0, no interlace
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
                + chunk(b"IEND", b""))


def exr_half_a(path: str, matte: np.ndarray) -> None:
    """OpenEXR 2 single-part scanline file: channel "A" HALF, NO_COMPRESSION (one line per block)."""
    h, w = matte.shape

    def attr(name: str, kind: str, data: bytes) -> bytes:
        return name.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(data)) + data

    chlist = b"A\0" + struct.pack("<iB3xii", 1, 0, 1, 1) + b"\0"  # HALF, pLinear 0, sampling 1x1
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = (struct.pack("<ii", 20000630, 2)
              + attr("channels", "chlist", chlist)
              + attr("compression", "compression", b"\0")
              + attr("dataWindow", "box2i", box)
              + attr("displayWindow", "box2i", box)
              + attr("lineOrder", "lineOrder", b"\0")
              + attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
              + attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
              + attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
              + b"\0")
    rows = matte.astype("<f2")
    line = 8 + 2 * w  # y, data size, then the pixels
    start = len(header) + 8 * h
    offsets = struct.pack(f"<{h}Q", *(start + y * line for y in range(h)))
    with open(path, "wb") as f:
        f.write(header + offsets)
        for y in range(h):
            f.write(struct.pack("<ii", y, 2 * w) + rows[y].tobytes())


def main() -> int:
    with open(sys.argv[1]) as f:
        s = json.load(f)
    w, h, first, fmt = s["width"], s["height"], int(s["first"]), s["format"]
    empty = []
    for i, key in enumerate(s["keys"]):
        # "" = a frame Follow Subject skipped (empty alpha, decision 87): black, as in the plugin
        matte = read_matte(s["cache_root"], key, w, h) if key else np.zeros((h, w), np.float32)
        if s.get("limit"):
            alpha = transport.read_frames_range(s["input"], i, 1)[0]
            if alpha.shape[2] == 4:
                matte = matte * np.clip(alpha[..., 3].astype(np.float32), 0.0, 1.0)
        if float(matte.max()) < EMPTY_MAX:
            empty.append(first + i)
        path = os.path.join(s["out_dir"], f"{s['name']}.{first + i:04d}.{EXT[fmt]}")
        if fmt == "png16":
            png16(path, matte)
        elif fmt == "exr":
            exr_half_a(path, matte)
        else:
            transport.write_mattes(path, matte[np.newaxis])
    print(json.dumps({"empty_frames": empty, "files": len(s["keys"])}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
