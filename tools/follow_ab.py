#!/usr/bin/env python3
"""A/B of the ROI modes (decision 87, issue #11): Fixed vs Follow subject at several Chunk Sizes, through ltxag-run.

  follow_ab.py --src DIR --ltxag-run PATH --state-dir DIR --work DIR [--ref DIR] [options]

--src: an RGBA PNG sequence (8 or 16 bit; the alpha is the ROI, e.g. a dilated silhouette of the subject),
frames numbered by the last digits of the file names. --ref (optional): a reference matte sequence (grey or RGB
PNG, first channel used), matched by frame number. Builds one LTXA input in --work, then runs ltxag-run for every
mode (fixed, follow) x chunk size (33/73/145 -> quarter/half/full), and scores each run against the reference
inside the scoring region (the source alpha > 0.05, grown by --score-dilate px): mean absolute error, and IoU of
matte > 0.5 vs reference > 0.5, per frame and per chunk; plus the empty chunks (86) and the retries (87) from
ltxag-run's record. Writes <work>/follow_ab.json and <work>/follow_ab.txt (a short table), and prints the table.

Real model: pass --config (the plugin's config.conf: model_dir, ltx_python, licence) and, if needed,
--embeddings / --job-python. --dummy runs the dummy worker (no GPU; for testing this script). Nothing here
names any media: every path comes from the arguments. Needs numpy only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time
import zlib

import numpy as np

SIZES = {33: "quarter", 73: "half", 145: "full"}
EMPTY_MAX = 0.05  # the ROI / empty-chunk threshold (roi.h, job.py)


# ---- PNG (numpy + zlib) ----

def read_png(path: str) -> np.ndarray:
    """(H, W, C) float32 in 0..1. Grey, grey+alpha, RGB, RGBA; 8 or 16 bit; no interlace, no palette."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    pos, idat, hdr = 8, [], None
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + n
    w, h, depth, ctype, _, _, interlace = hdr
    chans = {0: 1, 2: 3, 4: 2, 6: 4}.get(ctype)
    if chans is None or depth not in (8, 16) or interlace:
        raise ValueError(f"{path}: unsupported PNG (colour type {ctype}, depth {depth}, interlace {interlace})")
    bpp = chans * depth // 8
    stride = w * bpp
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8).reshape(h, stride + 1)
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        ft, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        if ft == 0:
            cur = line
        elif ft == 2:
            cur = (line + prev) & 0xFF
        else:  # Sub, Average, Paeth depend on the reconstructed left neighbour: per pixel byte
            cur = np.zeros(stride, np.int32)
            for x in range(stride):
                a = cur[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                if ft == 1:
                    p = a
                elif ft == 3:
                    p = (a + b) // 2
                else:
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if pa <= pb and pa <= pc else b if pb <= pc else c
                cur[x] = (line[x] + p) & 0xFF
        out[y] = cur
        prev = cur
    if depth == 16:
        px = out.view(">u2").reshape(h, w, chans).astype(np.float32) / 65535.0
    else:
        px = out.reshape(h, w, chans).astype(np.float32) / 255.0
    return px


def frame_files(folder: str) -> dict[int, str]:
    files = {}
    for name in sorted(os.listdir(folder)):
        m = re.search(r"(\d+)\.png$", name, re.IGNORECASE)
        if m:
            files[int(m.group(1))] = os.path.join(folder, name)
    if not files:
        raise SystemExit(f"no numbered .png files in {folder}")
    return files


def read_matte(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        data = f.read()
    magic, _, w, h, n, c = struct.unpack("<4sIIIII", data[:24])
    assert magic == b"LTXM" and (n, c) == (1, 1), path
    return np.frombuffer(data[24:], "<f2").reshape(h, w).astype(np.float32)


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    """Square dilation by px pixels (separable max of shifted copies)."""
    out = mask.copy()
    for axis in (0, 1):
        src = out.copy()
        for d in range(1, px + 1):
            out[tuple(slice(d, None) if a == axis else slice(None) for a in range(2))] |= \
                src[tuple(slice(None, -d) if a == axis else slice(None) for a in range(2))]
            out[tuple(slice(None, -d) if a == axis else slice(None) for a in range(2))] |= \
                src[tuple(slice(d, None) if a == axis else slice(None) for a in range(2))]
    return out


# ---- the runs ----

def build_ltxa(src: dict[int, str], path: str) -> tuple[int, int, int, list[np.ndarray]]:
    """The LTXA input (RGBA float16, rows top-down) and the scoring source alphas."""
    numbers = sorted(src)
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise SystemExit("the source frames must be contiguous")
    first = read_png(src[numbers[0]])
    h, w, c = first.shape
    if c != 4:
        raise SystemExit("the source must be RGBA (its alpha is the ROI)")
    alphas = []
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIIII", b"LTXA", 1, w, h, len(numbers), 4))
        for n in numbers:
            px = first if n == numbers[0] else read_png(src[n])
            if px.shape != (h, w, 4):
                raise SystemExit(f"frame {n}: {px.shape} differs from {(h, w, 4)}")
            px.astype("<f2").tofile(f)
            alphas.append(px[..., 3] > EMPTY_MAX)
    return w, h, numbers[0], alphas


def run_cli(a, inp: str, first: int, mode: str, size: int, out: str) -> dict:
    cmd = [a.ltxag_run, "--state-dir", a.state_dir, "--in", inp, "--first", str(first), "--out", out,
           "--name", "m", "--format", "matte", "--overwrite", "--chunk", SIZES[size], "--hold", a.hold,
           "--colour", a.colour, "--roi", "alpha", "--roi-margin", str(a.roi_margin)]
    if mode == "follow":
        cmd.append("--roi-follow")
    for flag, value in (("--config", a.config), ("--embeddings", a.embeddings), ("--job-python", a.job_python),
                        ("--precision", a.precision)):
        if value:
            cmd += [flag, value]
    if a.dummy:
        cmd += ["--dummy", "--dummy-seconds", str(a.dummy_seconds)]
    cmd += a.extra
    print("$ " + " ".join(cmd), file=sys.stderr, flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(p.stderr)
    try:
        rec = json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        rec = {"state": "failed", "message": "no record"}
    rec["exit_code"], rec["wall_seconds"] = p.returncode, round(time.time() - t0, 1)
    return rec


def score(a, rec: dict, out: str, first: int, n: int, ref: dict[int, str] | None, regions: list[np.ndarray]) -> dict:
    per_frame = []
    mae_of, iou_of = {}, {}
    for i in range(n):
        number = first + i
        path = os.path.join(out, f"m.{number:04d}.matte")
        row = {"frame": number, "mae": None, "iou": None, "max": None}
        if os.path.exists(path):
            matte = read_matte(path)
            row["max"] = round(float(matte.max()), 4)
            region = regions[i]
            if ref is not None and number in ref and region.any():
                r = read_png(ref[number])[..., 0]
                row["mae"] = round(float(np.abs(matte - r)[region].mean()), 5)
                pm, pr = (matte > 0.5) & region, (r > 0.5) & region
                union = int((pm | pr).sum())
                row["iou"] = round(float((pm & pr).sum()) / union, 4) if union else 1.0
                mae_of[number], iou_of[number] = row["mae"], row["iou"]
        per_frame.append(row)
    # Chunks in plate numbers: staged order (Reverse) without the skipped frames (Follow), as ltxag-run planned.
    skipped = set(rec.get("skipped_frames") or [])
    staged = [first + i for i in range(n) if first + i not in skipped]
    if "--reverse" in a.extra:
        staged.reverse()
    per_chunk = []
    for k, (start, length, *_) in enumerate(rec.get("chunks") or []):
        frames = staged[start:start + length]
        maes = [mae_of[f] for f in frames if f in mae_of]
        ious = [iou_of[f] for f in frames if f in iou_of]
        per_chunk.append({"chunk": k + 1, "first": min(frames), "last": max(frames),
                          "mae": round(float(np.mean(maes)), 5) if maes else None,
                          "iou": round(float(np.mean(ious)), 4) if ious else None})
    maes, ious = list(mae_of.values()), list(iou_of.values())
    return {"per_frame": per_frame, "per_chunk": per_chunk,
            "mean_mae": round(float(np.mean(maes)), 5) if maes else None,
            "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
            "worst_chunk_iou": min((c["iou"] for c in per_chunk if c["iou"] is not None), default=None),
            "empty_frames": rec.get("empty_frames")}


def table(runs: list[dict]) -> str:
    head = f"{'run':<14}{'state':<8}{'chunks':>7}{'empty':>7}{'retry ok':>9}{'MAE':>9}{'IoU':>8}{'worst IoU':>10}{'s':>8}"
    lines = [head, "-" * len(head)]
    for r in runs:
        rec, sc = r["record"], r["score"]
        retried = rec.get("retried_chunks") or []
        fmt = lambda v, d: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
        lines.append(f"{r['mode'] + ' ' + str(r['chunk']):<14}{rec.get('state', '?'):<8}"
                     f"{len(rec.get('chunks') or []):>7}{len(rec.get('empty_chunks') or []):>7}"
                     f"{sum(1 for c in retried if c[3]):>4}/{len(retried):<4}"
                     f"{fmt(sc['mean_mae'], 4):>9}{fmt(sc['mean_iou'], 3):>8}{fmt(sc['worst_chunk_iou'], 3):>10}"
                     f"{fmt(rec.get('total_seconds'), 0):>8}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="RGBA PNG sequence folder (alpha = ROI)")
    ap.add_argument("--ref", help="reference matte PNG sequence folder (optional)")
    ap.add_argument("--ltxag-run", required=True, help="path to ltxag-run")
    ap.add_argument("--state-dir", required=True, help="ltxag-run's state folder (absolute)")
    ap.add_argument("--work", required=True, help="working folder: the LTXA input, mattes, results")
    ap.add_argument("--chunks", default="33,73,145", help="chunk sizes (33,73,145)")
    ap.add_argument("--modes", default="fixed,follow", help="ROI modes (fixed,follow)")
    ap.add_argument("--hold", default="1", help="Frame Hold passed to ltxag-run (default 1: off)")
    ap.add_argument("--colour", default="bypass", help="Input Colour (default bypass: PNGs are display-referred)")
    ap.add_argument("--roi-margin", type=int, default=64)
    ap.add_argument("--score-dilate", type=int, default=0, help="grow the scoring region by N px")
    ap.add_argument("--config"), ap.add_argument("--embeddings"), ap.add_argument("--job-python")
    ap.add_argument("--precision")
    ap.add_argument("--dummy", action="store_true", help="the dummy worker (no GPU; tests this script)")
    ap.add_argument("--dummy-seconds", type=float, default=0.2)
    ap.add_argument("extra", nargs="*", help="more ltxag-run arguments after --")
    a = ap.parse_args()
    for name in ("state_dir", "work"):
        setattr(a, name, os.path.abspath(getattr(a, name)))
    os.makedirs(a.work, exist_ok=True)
    sizes = [int(v) for v in a.chunks.split(",")]
    modes = a.modes.split(",")
    if any(s not in SIZES for s in sizes) or any(m not in ("fixed", "follow") for m in modes):
        raise SystemExit("--chunks from 33,73,145; --modes from fixed,follow")

    src = frame_files(a.src)
    ref = frame_files(a.ref) if a.ref else None
    inp = os.path.join(a.work, "input.ltxa")
    w, h, first, alphas = build_ltxa(src, inp)
    regions = [dilate(al, a.score_dilate) if a.score_dilate else al for al in alphas]
    n = len(alphas)
    print(f"input: {n} frames {w}x{h} from {first}; reference {'yes' if ref else 'no'}", file=sys.stderr)

    runs = []
    for mode in modes:
        for size in sizes:
            out = os.path.join(a.work, f"{mode}_{size}")
            os.makedirs(out, exist_ok=True)
            rec = run_cli(a, inp, first, mode, size, out)
            runs.append({"mode": mode, "chunk": size, "record": rec, "score": score(a, rec, out, first, n, ref, regions)})
    result = {"frames": n, "width": w, "height": h, "first": first, "reference": bool(ref),
              "score_dilate": a.score_dilate, "runs": runs}
    with open(os.path.join(a.work, "follow_ab.json"), "w") as f:
        json.dump(result, f, indent=1)
    text = table(runs)
    with open(os.path.join(a.work, "follow_ab.txt"), "w") as f:
        f.write(text)
    sys.stdout.write(text)
    return 0 if all(r["record"].get("exit_code") == 0 for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
