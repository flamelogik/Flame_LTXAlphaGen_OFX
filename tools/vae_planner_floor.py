#!/usr/bin/env python3
# Decision 82: the free GPU memory upstream's DiffVAE decode planner needs per chunk, on a grid
# (CPU only, no model run). The worker passes 2x width/height (stage 1 native), so does this.
# Usage: <LTX venv python> tools/vae_planner_floor.py <video VAE .safetensors> [--native]
# --native: plan for the native size, as the worker's fallback does when the 2x plan finds no tile.
# Prints "w h frames GB"; vram_estimate.cpp kPlanner is fitted to it (a + b x Mpx per frame count).
import sys

import torch
from ltx_pipelines.utils.helpers import tiling_config_for_vae

vae = sys.argv[1]
scale = 1 if "--native" in sys.argv[2:] else 2
GB = 1024**3


def ok(h, w, f, free):
    try:
        tiling_config_for_vae(vae, height=h, width=w, num_frames=f, device=torch.device("cpu"), free_bytes=int(free))
        return True
    except ValueError as e:
        if "Cannot fit" in str(e):
            return False
        raise


for w, h in ((640, 352), (960, 544), (1280, 736), (1600, 896), (1920, 1088), (2048, 1088), (2560, 1440), (3840, 2176)):
    for f in (9, 17, 33, 49, 73, 97, 121, 145):
        lo, hi = 0.0, 600.0
        while hi - lo > 0.02:
            m = (lo + hi) / 2
            (hi, lo) = (m, lo) if ok(scale * h, scale * w, f, m * GB) else (hi, m)
        print(w, h, f, f"{hi:.2f}")
