# worker: weight offload and low-memory runs (decision 82)

Worker side of the Memory tiers (`ofx/MEMORY.md` has the plugin side). Split out of `worker/CLAUDE.md` (user, 2026-12-05).

## Weight offload (decision 82, PROPOSED, built 2026-12-05 on `feature/offload`)

- `--offload off|ram|disk` → upstream `OffloadMode` NONE/CPU/DISK (`ltx_pipelines/utils/types.py:187`) into
  `ICLoraPipeline(offload_mode=)` (`ic_lora.py:305` → `DiffusionStage.from_checkpoint`, `blocks.py:314-400`):
  `StreamingModelBuilder` streams the transformer blocks through 2 GPU slots (`block_streaming/builder.py:52`).
  CUDA + fp8 only (`offload_for`: MPS ignores it, another precision is an error; streaming supports bf16 and
  fp8-cast, `blocks.py:362-390`). **Bytes:** RAM pins every block in the fp8-cast layout (`derive_layout` keeps fp8,
  `utils.py`; ~27 GB RssAnon) after reading the bf16 file once; Disk re-reads the **bf16 file (42 GB) on every
  step** via safetensors (`disk.py` `DiskBlockReader.read_into`) and downcasts on the CPU. An fp8 copy on disk
  (like the fp16 copy, 68) would halve that read and the cold build; NOT built (needs a Setup step, 21 GB, its
  own embeddings ident), UNVERIFIED that `fp8_cast` loads it unchanged.
- **Resident (55 extended):** with offload the streaming wrapper is built once (`_prepared_builder().build`,
  as `_streaming_model`, `blocks.py:201-225`) and kept for the job, Unload on or off (job.py `rebuild_transformer`
  is true only for GPU-only with Unload on; with Unload on the server ends after the job); `drop_transformer` calls
  `teardown()` + `dispose()`. Another offload mode or VRAM cap restarts the server (`request_matches`).
- **Replacing a resident server** (verified 2026-12-05): a request the server can't serve (`request_matches`: precision,
  model folder, offload mode, VRAM cap, `rebuild_transformer`) gets `restart`; the server leaves its loop, writes its
  info file as state `exiting` (pid kept), removes the socket, releases the engine (`Server.release`), removes the
  info file and exits. job.py (`ResidentChannel`) waits for that pid to be gone (`_wait_gone`, reaping a child of
  its own; `$LTXAG_EXIT_WAIT`, 120 s) before it starts the next server, and a server found `exiting` is waited for
  the same way; not gone in time is an error, never a second load next to it. So the plugin's per-run Unload on
  (`ofx/MEMORY.md` "Per-run overrides") after an Unload-off run restarts the kept GPU-only server, and the new one
  loads only after the old one's memory is free. Offload requests ask for no rebuild, so a matching server is
  reused (the wrapper stays; release per chunk below) and exits after the job if Unload is on; the plugin never
  turns Unload on for offload (its estimate does not depend on it). Measured (`tools/unload_restart_smoke.py`, fp8
  960×540×49): run 1 Unload off held 20.2 GB; run 2 Unload on: `restart`, old pid gone 1.0 s later, new server
  started 1 ms after that; GPU back to the 0.4 GB baseline in between; matte ok. `release()` left 18.3 GB
  reserved for a kept GPU-only transformer (something else still references it), freed by the exit itself.
  pytest: `test_offload.py` against `tests/fake_resident.py` (order, the `exiting` wait, the timeout error).
- **Release per chunk** (`Engine.release_for_chunk`, before each chunk, CUDA + offload + kept server): the kept
  wrapper (2.4 GB at HD, 2.0 at 720p; measured as reserved before/after its build) stays on the GPU through the
  decode, so the DiffVAE planner is asked for the native-size plan (`tiling_config_for_vae(free_bytes=)`,
  `helpers.py:150`) with upstream's budget (`activation_budget_bytes`, `devices.py:134`), minus the wrapper if it
  isn't built yet. No tile: the chunk runs upstream's own ctx (`resident_ctx` → `_transformer_ctx`, built and torn
  down around the denoise loop, `blocks.py:554` → `508-510` → `_streaming_model` `200-220`), so the decode gets the
  memory; the next chunk asks again. **Safety net** (`Engine.stream`): a chunk refused anyway (no decode tile
  even natively) while the wrapper is held drops it and is retried once; the refusal is raised in
  `stream_chunks`' eager set-up (`ic_lora.py:700` `_prepare_run` → `486` `ensure_tiling_config` →
  `diffusion_tiling.py:402-403`) before the lazy denoise and decode generators (`ic_lora.py:738`, `791`, `807`),
  so no work is lost. Refused again = `too_large` as before. HD 2 × 33 (`tools/offload_measure.sh`): 8 GB cap,
  every chunk released (the conservative side: chunk 1 also ran with the wrapper held in the earlier A/B),
  48.0 / 49.8 s; 12 GB cap, built once and kept, 43.8 (incl. 7.2 s build) / 38.1 s; both PASS (error 0.0023-0.0026). The info file has `rss_gb` (RssAnon) for the plugin's RAM check.
- **Diagnostics:** `--sim-vram-gb` / `$LTXAG_SIM_VRAM_GB`: `torch.cuda.set_per_process_memory_fraction`
  (`torch/cuda/memory.py:173`) caps torch's allocator; `free` reports what is left of the cap. Not covered: the
  CUDA context (~0.7 GB) and non-torch allocations, other processes on the real card, PCIe/disk speed of a
  smaller machine. Host RAM is simulated only in the plugin's preflight (`ofx/CLAUDE.md` 82);
  `tools/offload_measure.sh` takes `MEM_CAP=` (a `systemd-run --user --scope -p MemoryMax=` cgroup, no root:
  pinned memory and page cache count; exceeding it gets the worker OOM-killed).
- **Measured** (`tools/offload_measure.sh`, RTX PRO 6000, fp8, one process, chunks 33/73/145 in a row, transformer
  kept; GPU = nvidia-smi incl. context; step = median of steps 2-8):

  | Clip, mode | Step 33/73/145 | Chunk 33/73/145 | GPU 33/73/145 | Host RssAnon |
  |---|---|---|---|---|
  | 720p Off | 1.26/2.91/6.90 s | 21/31/69 s | 24.2/29.7/38.4 GB | 2.7-6.5 GB |
  | 720p RAM | 1.31/3.02/7.05 s | 21/31/71 s | 7.7/12.9/22.1 GB | 30-34 (36 loading) |
  | 720p Disk (page cache) | 1.74/3.14/7.17 s | 20/33/72 s | 8.1/13.2/22.4 GB | 5.4-9.0 GB |
  | HD Off | 3.40/8.78/23.3 s | 42/86/221 s | 29.5/41.0/56.9 GB | 2.9-14.6 GB |
  | HD RAM | 3.41/8.80/23.3 s | 42/86/223 s | 12.7/24.3/41.6 GB | 34-42 GB |
  | HD Disk (page cache) | 3.51/9.28/23.4 s | 38/113/224 s | 13.1/24.7/41.7 GB | 7.1-17.3 GB |

  Build (warm page cache): Off 6.6 s, RAM 7.0 s, Disk 1.4 s; **RAM cold** (file not cached) 323 s, as the mmap
  read runs at 0.12 GB/s (42.5 GB, peak RSS 72 GB incl. file pages). A rebuild per chunk (the old Unload-on path) costs
  nothing measurable while cached (21.6/20.5 s per chunk vs 21.4 kept), RssAnon 13 → 19 GB between chunks.
  **Disk, cold** (file not cached, `MEM_CAP=24G` so it can't be): ~300 s per step (720p × 33), i.e. ~40 min per
  chunk: 42 GB per step at 0.12-0.14 GB/s from the test box's local RAID (dd: O_DIRECT 0.33, buffered 0.38 GB/s).
  NVMe at 3-7 GB/s would be ~6-14 s per step (UNVERIFIED). Disk only pays where the file stays in page cache,
  i.e. where RAM would fit anyway; ship it, if at all, as a last resort with that warning (OPEN).
  HD × 73 RAM ran inside a 64 GB cgroup (`MEM_CAP=64G`, RssAnon peak 39 GB). Offload costs ≤ 4 % per step at
  73/145 frames (the copies hide behind the compute), up to 38 % for Disk at 720p × 33.
- **Mattes:** RAM and Disk are bit-identical to Off at 720p (all chunks) and HD 33/73, and to each other
  everywhere. They differ only when the free GPU memory differs: upstream sizes the DiffVAE decode tiles from
  `cuda_activation_budget_bytes` (`ltx_core/devices.py:93`, honours the torch cap), so Off at HD 145 (23 GB
  resident transformer, less free) differs from RAM/Disk (mean 0.00042, p99 0.002), and 720p × 33 under a
  12 GB cap from uncapped (mean 0.00044). So offload stays out of the cache key, as free memory always has.
- **12 GB cap:** only 720p × 33 runs (RAM/Disk, peak 5.4-5.8 GB, the decode tiles shrink); 720p × 73 and HD × 33
  fail before inference: the decode planner finds no tile (min 80f × 320², `diffusion_tiling.py:402`;
  `classify` → `too_large`, whose text now names Chunk Size). GPU-only fails as expected. **16 GB cap:** 720p × 33 and × 73 run (73 also
  under 14.5), 720p × 145 and HD × 33 are refused. **The floor is the planner's**, not the run: it budgets the
  2× width/height the worker requests (stage 1 native) though the decode is native, and needs free (cap minus
  torch reserved) ≥ 720p 9.3/12.1/13.6, HD 16.8/22.8/26.1 GB at 33/73/145 (`tools/vae_planner_floor.py`, bisected on the CPU with
  `tiling_config_for_vae(free_bytes=)`, `utils/helpers.py:150`; linear in Mpx per frame count).
  (Numbers above: before the native-plan fallback below.)
- **Native decode plan (fallback, 2026-12-05).** `Engine.stream` calls `stream_chunks` as before; only if upstream's
  default plan refuses (`NO_DECODE_TILE`, raised in its set-up, `ic_lora.py:486`, before any denoising) it plans
  again for the native size with the same call upstream makes (`tiling_config_for_vae(vae, height=hp, width=wp,
  num_frames, diffvae_optimization, device)`, `helpers.py:150`) and passes the `TileSizeConfig` as
  `stream_chunks(tiling_config=)` (`ic_lora.py:682`; a concrete config is only validated against the VAE grid,
  `helpers.py:228`, `tiling.py:846`). Every run that fitted the default plan makes the identical call: GPU-only HD
  × 33 old vs new code bit-identical (A/B). Native floor: 720p 33/73 4.8/5.4, HD 33/73/145 6.6/8.1/9.1 GB
  (`vae_planner_floor.py --native`). `--native-decode-plan` (A/B only) skips the default plan.
- **A/B** (2026-12-05, RTX PRO 6000, fp8, one chunk, torch caps; `tools/offload_measure.sh`; peak = nvidia-smi):

  | Clip, mode, cap | Plan | Decode | Peak GPU | Matte vs uncapped (mean / p99 / max) |
  |---|---|---|---|---|
  | HD × 33 RAM, none | default = native (1 tile, identical) | 5.7 s | 12.7 GB | - |
  | HD × 33 RAM, 16 GB | native (default refused) | 7.1 s | 9.9 GB | 0.00066 / 0.0024 / 0.90 |
  | HD × 33 RAM, 12 GB | native | 7.9 s | 9.9 GB | 0.00065 / 0.0024 / 0.97 |
  | HD × 33 RAM rebuilt, 10 / 8 GB | native | 9.6 / 11.7 s | 9.1 / 7.6 GB | (8 GB) 0.00064 / 0.0024 / 0.95 |
  | 720p × 33 RAM, 12 GB | default / native forced | 4.6 / 3.2 s | 5.4 / 6.1 GB | 0.00078 / 0.0033 / 0.93 vs 0.00079 / 0.0033 / 0.98 |
  | 720p × 73 RAM, 12 GB; HD × 73 RAM, 16 GB | native | 6.8 / 17.0 s | 9.7 / 16.0 GB | runs (were refused) |

  Differences vs uncapped are what any change of the decode tiles gives (0.1-0.2 % of pixels > 0.1, isolated;
  default vs native under the same cap: the same size); error vs the synthetic truth unchanged (HD 0.0033,
  720p 0.0034). Not run: HD × 73 under 12 GB / 10 GB (OOM in the reference encode, 2.3 GB), 720p × 145 under
  10, HD × 145 under 16 or 24 (OOM before the denoise), so those need more than the floor. GPU-only, HD × 73,
  transformer kept, 32 GB cap: ran (28.0 GB peak allocated). With the wrapper kept, HD 2 × 33 under 8 GB:
  chunk 2 refused even natively (2.4 GB held); rebuilt per chunk: both ran. Hence the release per chunk above (`ofx/MEMORY.md`).

