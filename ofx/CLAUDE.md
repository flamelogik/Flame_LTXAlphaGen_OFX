# ofx/ — the C++ plugin

Part of the design notes (root `CLAUDE.md` has the overview and the decision index).

## Source files

- `src/plugin.cpp`: the effect (params, layout, gate, preflight, Process, render, defaults,
  Collect Logs, job and setup watchers). `chunk_plan.*`: planner, crossfade weights, Chunk Size
  table, Auto hold plan (75). `motion.*`: motion per staged frame (75, pure). `roi.*`: ROI scan
  and box math (pure). `cache.*`: keys, reads (mtime refresh), pending
  markers, purges, age+LRU sweep, stale staging sweep.
- `src/transport.*`: staged frame files, written with `write()`, never mmap (no SIGBUS in Flame).
- `src/process.*`: `posix_spawn` in its own process group with a cleaned env (strips `PYTHON*`,
  `LD_LIBRARY_PATH`, `LD_PRELOAD`, `HF_TOKEN`; macOS also `DYLD_*`); detached launch via `sh &`.
- `src/vram_estimate.*`: the memory model (decisions 34/56; offload 82). `src/offload.*`: host-RAM need and the
  memory simulation (82, pure). `src/log.*`, `env_info.*`,
  `marker.*` (marker + overlay), `user_config.*`, `half.h` (F16C; NEON on ARM64).
- `src/platform.h` (64): `stagingDir`, `queryVram`, `queryGpuProcesses`, `processName`,
  `platformSnapshot`, `showTextFile`; CMakeLists.txt picks the files (another OS stops configure).
  Linux: `platform_linux.cpp` (/dev/shm, /proc, zenity licence window) + `platform_linux_nvml.cpp`
  (NVML via dlopen). macOS below.

## Params, defaults, gate

- **11/19.** Per-node "Unload GPU": earlier nodes resident, last node unloads (`worker/CLAUDE.md`).
- **12/32.** Per-node VRAM reserve for Flame in GB; built-in default = 5% of the VRAM *free* at
  plugin load.
- **18/21.** Settings per user (`~/.config/ltx-alphagen/config.conf`). Three-level defaults for
  precision, unload and reserve: built-in → user default ("Save Default") → per node.
- **34.** No silent downgrade. (a) Built-in default precision is bf16 only if a full HD 145-frame
  chunk fits in free VRAM minus the reserve, else fp8. (c) Each run warns if the node's precision
  may not fit (56). Both use the size-aware estimate.
- **38.** Licence + model gate: release builds enforce it; dev builds bypass it unless "Enforce
  Gate". Ready = `models_ready` + `ltx_python` exists + accepted licence hash.
- Setup is its own process; the node learns it finished (Mac test 2026-10-13: "Models: NO" until
  the next edit) from a **setup watcher** thread (config polled every 2 s, up to 4 h;
  `refreshSetupUi` off-thread) and from **render** when the gate opens. UNVERIFIED in Flame.
- Trailing `/` in folder params is stripped (".../models/" would look like another folder and
  restart the worker).

## UI and outputs

- **37/52.** Layout follows Flame's rules (below). Tab 1: Alpha Gen, Performance, Chunking, ROI,
  Cache, Motion (6 columns; Motion took over the spacer column and holds Frame Hold + the
  Version label "0.2.0 (git hash)", so a Flame test shows which build is loaded), so Licence,
  Models, Support overflow to tab 2, which Flame names "Setup" after the 2nd OFX page. Layout
  in Flame UNVERIFIED since 74.
- **41.** Plain string fields get a caption label above them ("Token used HH:MM, not stored").
- **44.** Frames without a matte show a faint "no media"-style marker in the matte output: stripes
  at 0.08, caption at 0.30 (PROCESSING / NOT CONNECTED / NOT SUPPORTED; "Show Marker" off gives
  plain black), and, always drawn, SETUP REQUIRED / MATTE MISSING / FAILED / CANCELLED (59, 71).
- **46.** Paths logged as-is; Collect Logs asks users to review the bundle. **48.** Flame forces an
  RGBA output; alpha (Flame's matte output) carries the matte or marker.
- **58.** **Image output = matte overlay:** source × (1 − 0.3·m) + magenta (1, 0, 1) × 0.3·m per RGB
  channel, in the source's colour space (`overlayPixel`, `marker.h`; 50% was too opaque). Frames
  without a matte show the plain source. Render-only: the cache key is unchanged.
- **59.** **SETUP REQUIRED shows on both outputs** (image = the marker, grey on black), so a node
  viewed on its image output doesn't look like a working pass-through (0.1.1).
- **71.** **Processed record** (DECIDED, user, 2026-10-13): never processed → source + white matte
  (footer "Not processed"). Processed and no matte (purged/swept, another machine, source or
  settings changed, failed/cancelled job) → MATTE MISSING etc. on both outputs, an error footer,
  then `render` throws `kOfxStatFailed`, so a buried node can't fail silently. The record is the
  hidden `roiState` (written by every launched Process since 0.1.3, saved and copied with the
  node); Purge Cache (node) clears it. A duplicate errors too: a copy shares every param, and a
  content record couldn't tell it from an upstream change (user chose the error). How Flame
  shows a failed render, and whether Batch Render stops: UNVERIFIED (test in Flame).
- **78. One Process at a time** (2026-11-16, Flame test on UHD: clicks queued behind the blocked UI
  thread, or delivered during the modal VRAM question, ran a second full `process()` while the first
  job held the GPU; the second job hit the busy worker and died). `process()` holds a process-wide
  flag for the whole call and refuses while `anyJobActive` (cache.h: a pending marker with a live
  pid; the plugin's own pre-launch markers count for 120 s only). Not in the cache key.
  UNVERIFIED in Flame; `test_cache` covers `anyJobActive`.
- **79. Preparing window** (2026-11-16: UHD from a slow source took ~3.5 min of silent fetching before
  job.py's window). `process()` launches `worker/prep_window.py` (detached, job.py's Python, `-I -B`)
  before `computeRoi`; it reuses `oslayer.ProgressWindow` (zenity / Swift helper). Status
  `<fraction>\n<text>\n` in `stagingDir()/ltxag_<flame pid>_prep.txt` (atomic rename, <= 4/s; file
  gone = window closes), Cancel marker `..._prep.cancel`, checked before every frame in both loops
  and after the preflight: partial staging removed, status "Cancelled", no popup. Fraction covers
  both passes; time left assumes the staging pass costs what the scan did. The VRAM question keeps
  the window open with a hint. `error()` and RAII close it; closed right after job.py launches.
  UNVERIFIED in Flame: painting while the UI thread is blocked, real zenity and its stacking with
  Flame's Yes/No, the macOS helper. Tests: ctest `prep_status`, `test_prep_window.py`, system test
  `prep_window` (fast tier).
- **80. Per-run matte index** (user, 2026-11-16; a Neat Video source gives different pixels on re-render, so
  the exact-hash key missed and 71 aborted the export: no valid output). A matte made by Process stays
  valid until the user reprocesses: a source that differs never withholds or fails it. Process writes
  `<root>/index/<run>.idx` (plugin only: header with param signature, per frame the existing matte key
  + a 32x18 RGB thumbnail; `matte_index.*`); the run id (job id) is the `;<run>` tail of `roiState`,
  so it is saved and copied with the node and cleared by Purge Cache (node). render: index applies
  only while its signature equals the current one (settings changes still miss), frame -> key ->
  matte, always used; a thumbnail difference above `kSourceChangedThreshold` (0.05, tunable, mean
  |diff| of cell means / (mean + floor 0.01); grain 0.014-0.038, other picture 0.15+) only sets the
  footer "Source changed since Process" (WARN once per run). Missing file / frame outside the index:
  PROCESSING and 71 as before. No index (old caches, Purge All): the exact lookup, unchanged. **Copies
  keep referencing the same results; reprocessing a copy gives it its own run** (changes 71's duplicate
  error). Purge Cache (node) deletes by the index without fetching frames (the old fetch path remains
  as the fallback); purging one of two nodes sharing a run removes both's mattes. Indexes age out with
  the 30-day sweep (not in the 50 GB cap), Purge All removes them. UNVERIFIED in Flame and with
  Neat Video: whether its variation stays under 0.05 (DEBUG logs the difference per frame).
- **PROCESSING race (49):** the plugin writes the frames' pending markers itself (Flame's pid)
  just before launching; job.py rewrites them with its pid. Otherwise Flame's render right after
  the button press beat job.py (~50 ms) and showed NOT PROCESSED for the whole job. The plugin's
  watcher clears them if no job status appears within 60 s.

## Cache (decision 36)

- `<root>/<k[0:2]>/<key>.matte` (LTXM header + fp16, ~4 MB per HD frame); key = hash(source frame
  hash, `v1|cs=…|prec=…|model=ltx2.5-alphagen0.9-recipe1` or `dummy-0.3`, + ROI part, 63).
- Also in the root: `pending/<key>` (job pid), `jobs/<id>.json` (state, chunks_done,
  frames_done), `prompt-empty.safetensors`. Default root `~/.cache/ltx-alphagen/mattes`; sweep 30
  days / 50 GB cap in `describe` (once per Flame start). Purge Cache (node), Purge All.
- Known approximation: an identical source frame in another clip context reuses the first matte.

## Chunks, merge, ROI

- **26.** No scaling in the OFX; VRAM is the limit, except **72**: Process refuses a crop whose
  long side is ≥ 6000 px (6K, `kMaxLongSide`) with "scale outside the node or use the ROI"; the
  worker reports the decoder's refusal below that as `too_large` (`worker/CLAUDE.md`).
- **30/61.** Chunk Size dropdown **Auto, Full 145, Half 73, Quarter 33** (user 2026-10-12;
  `kSizeLen`/`kSizeOverlap` in `chunk_plan.h`), all 8n+1 (33 is the nearest valid quarter; a test
  checks it). Overlap goes with the size, 24 / 16 / 12. **Auto** (default) takes the longest size
  whose `estimateVramNeed` fits free + resident worker − reserve, else the smallest; Full without
  GPU memory info. Chosen in `process()` from the crop size; the preflight uses the chosen chunks.
  Not in the cache key (Process overwrites the whole clip). Trade-off: more seams, and the model
  may pick another main object per chunk (README warns).
- **74. Frame Hold** Off / Auto / 2x / 4x / 8x (index stored; 8x last so it can be dropped;
  worker side and A/B: `worker/CLAUDE.md`). A chunk keeps its size's model length:
  `heldChunkLen` = 1 + (size − 1)/hold source frames (145 → 73/37/19), `heldOverlap` =
  overlap/hold (min 2); the preflight gets the largest chunk's model frames. Key `|hold=k`
  (Off = the old key), like precision. Manifest `holds[]`, one per chunk.
- **75. Auto hold** (DECIDED, user 2026-10-17; per chunk, not mixed within a chunk: the model
  would see the speed change). `motion.*`: while staging, each crop frame → tone-mapped luma
  ≤ 512 px + 1/2, 1/4 pyramid; 8×8 cells (32 px at HD) block-matched to the previous frame (one
  coarse search per 2×2 cells, then ±2/±1), occluded/ambiguous cells dropped (moved match not
  < 60 % of no motion); frame motion = the max(3, 2 %)-th largest cell; **with an ROI only cells
  ≥ half inside the alpha** (> 0.05): ROI mattes may be loose garbage mattes, so no edge-based
  measure. Before Black Out. Coarse search reaches ~160 crop px (64 at f0 = 1, still above the
  4x threshold). 5 ms per HD frame with threads (12 at UHD), on Flame's main thread.
  `test_motion`: discs 24/64/128 px/frame read 26/66/128; a small disc in a garbage matte 64 → 64.
  `autoHolds`: per frame max(motion to both neighbours) → < 12 px 1x, < 40 2x, else 4x (A/B),
  spread ±4 frames; never 8x. `planAutoChunks`: uniform → the fixed plan; else greedy to the
  model-frame budget, a chunk's hold only rises (≥ every frame's need), cut before a rise after
  ≥ 17 frames (and room for both overlaps: no frame in three chunks), a fall runs to the budget,
  except (user, 2026-10-17) a fall before the middle of the hold's full chunk length that doesn't
  return to that hold within the length: cut at the middle (Full 4x: 18 of 37 frames),
  overlap max(2, base/hold), a short last chunk reaches back to half its full length; **never
  more model frames than the fixed plan at the highest hold found** (else that plan). Flame test
  2026-10-17 (120 frames 720p, mostly fast): Auto 617 model frames / 298 s vs fixed 4x 580 (the
  last chunk reached back to full length, overlapping 29 frames at 4x) → fixed: 541; Off 61.5 s;
  "notable improvement" (user). Memory is checked before
  staging against the 4x worst case (bounds any plan); Auto picks the chunk size the same way.
  Weights: `frameContributions` with the base overlap. Key `|hold=auto1` (bump with the
  thresholds). Log: motion median/max and the plan (`start+len@kx`), DEBUG motion per frame.
  System test `auto_hold`: 60 px jumps → 1x + 4x chunks; a slow clip → the Off plan. Thresholds
  from synthetic data only; OPEN: a tracked-camera case, real footage.
- **62.** Merge: **Smooth** (default) = crossfade weights shaped by smoothstep
  (`frameContributions(..., smooth)`), computed here; **Flow Warp** is done by job.py
  (`worker/CLAUDE.md`). Not in the cache key.
- **63.** **ROI = the picture's own alpha** (user 2026-10-12; `roi.*`, `computeRoi`). A second
  clip "ROI Matte" needed the General context (Flame then picked Filter, or every node had to be
  re-created) and confused users, so: **no ROI input, Filter context only.** Behaviour:
  - auto-detected at Process: an alpha that is opaque in every frame (nothing < 0.99, or RGB) = no
    ROI; else the alpha is the matte. Empty matte (nothing above 0.05) = an error. An unrelated
    varying alpha would be cropped: the `ROI` field ("Crop WxH" / "None (alpha opaque)") and the
    log show it;
  - box = **union over all frames** of pixels > 0.05, grown by **ROI Margin** (default 64, min 32),
    to **≥ 512 px per side** (enlarged around the centre, no resampling), rounded up to **×32**,
    slid inside the image;
  - cropped while staging (model, estimate and staging all see the crop); manifest `width/height`
    = crop, plus `full_width/full_height`, `roi`; job.py pastes each matte into a black full frame;
  - **Black Out Outside ROI** (default off): staged source × its alpha in the source colour space;
    no dilation (dilate upstream). Whether the model likes it: UNVERIFIED (A/B pending);
  - **Multiply Result by ROI** (default off): result × source alpha **at render time**
    (`applyRoiLimit`), toggles without reprocessing;
  - cache key `|roi=x,y,w,h,k<mask>` from the hidden `roiState` written at Process (active, box,
    mask, settings `m<margin>k<mask>`); no ROI = the old key. Settings changed since, or nothing
    processed and the alpha is a matte: `|roi=unprocessed` (NOT PROCESSED). Changed alpha
    *content* isn't detected: press Process again (README);
  - Flame may not show param hints, so labels say what they do. UNVERIFIED: that a matte on the
    node's matte socket arrives in the source alpha.
- **Limits:** Process stages and reprocesses the **whole clip** (~12.5 MB per HD frame staged).

## Preflight and the memory model (decisions 34, 56)

- **56. Warn instead of refusing, record every run, learn locally later.** The estimate comes
  from one 96 GB card, so unseen GPUs may be over- or under-estimated.
  - **Yes/No warning (built):** `sendMessage(eMessageQuestion)`; Yes processes, No cancels; no
    answer → proceed with a footer warning. Lists the estimate, free + LTX worker − reserve, and
    what Flame and other apps hold (NVML per process). A live resident worker's memory always
    counts as available, whatever its precision (a mismatch restarts it).
  - **Record (built):** the manifest carries estimate, free, total, resident, reserve, model size,
    GPU, driver, warned; the worker's `vram` line and job.py's `logs/vram_stats.csv` row are in
    `worker/CLAUDE.md`.
  - **Step 2, local correction (not planned until needed, user 2026-10-14):** one factor per precision = median(observed /
    predicted) over successful runs; inactive below ~10 runs; clamped ~0.8–1.3; falls slowly, rises
    fast after an OOM or near-OOM; in the user config, logged, with a "Reset estimate" action.
  - **Caveat:** a success only bounds the need from above, an OOM from below; use allocated /
    lowest-free numbers (not nvidia-smi).
- **Measurements** (official CLI, RTX PRO 6000 Blackwell 96 GB, fresh process per run incl. model
  load, Gemma loaded and freed in process):

  | Size | Frames | bf16 peak | fp8 peak | Time |
  |---|---|---|---|---|
  | 1920×1088 | 49 | 44.9 GB | 27.5 GB | ~73 s |
  | 1920×1088 | 97 | 51.7 GB | 34.1 GB | ~144 s |
  | 1920×1088 | 145 | **58.8 GB** | **41.3 GB** | ~239 s |
  | 3840×2176 | 49 | 67.8 GB | 54.1 GB | ~425 s |
  | 6144×3264 | 49 / 25 | — | fails | — |

  fp8 saves ~17 GB at no speed cost; HD needs ~0.145 GB and ~1.6 s per frame.
- **RTX A6000 48 GB** (Ampere, a user's `vram_stats.csv`, plugin 0.1.2/0.1.3, 2026-10-12/14):
  fp8 HD × 73 estimated 31.5, used 29.4–29.9 GB (4 runs), 268–290 s per chunk (~2.7× the
  Blackwell); bf16 HD Quarter (33) estimated 42.8, used 41.5 GB, lowest free 3.2 GB, ~115 s per
  chunk. The estimate is 1.2–2 GB high here (safe); its warnings for fp8 Full 145 (42.2 vs 42.1)
  and bf16 Half (48.7 vs 41.0) were declined, so those are untested.
- **Estimate** (`test_vram_estimate`): need = 19.5 GB (fp8) or 36.8 GB (bf16) + 0.0718 GB per
  Mpx·frame of the padded largest chunk + 0.70 GB per Mpx above HD + 1 GB; within 0.4 GB at HD.
- **Resident refit:** with the transformer kept, later chunks run the reference encode on top of
  it (A/B HD 2 × 145 fp8: chunk 1 peak 40.5 GB, chunk 2 52.2 allocated = 18.2 held + 34.0). So
  resident need = max(non-resident, T + 1.56 + 0.1088 GB per Mpx·frame + 0.7 + 1), T = held
  reserved (fp8 21.7, bf16 36.8). Covers 12 cases within 0.4–2.8 GB; in Flame 720p bf16 45.9
  estimated / 44.7 used, HD 180 fp8 resident 57.9 / 57.0.
- **MPS** (`mps` flag, decision 65): need = 44.5 + 0.231 GB per Mpx·frame + 1, fitted to the M1
  runs in `worker/CLAUDE.md`. Free memory on a Mac = min(working set, available RAM), so Auto picks
  Half or Quarter there. Over-committed Metal swaps instead of raising an OOM; the warning says so.
  Resident case on MPS: UNVERIFIED. fp16 (68) uses the bf16 model (equal at 720p; HD unmeasured).
- **Mac precision:** fp8 is refused at Process (MPS has none; 34) but stays in the dropdown (user
  2026-10-13: explains the difference, keeps stored indexes). **68:** `effectivePrecision()` makes
  "bf16" "fp16" if `transformer_fp16=1` (cache key, manifest, warning; the worker restarts).

## Weight offload (decision 82, PROPOSED, built 2026-12-05, branch `feature/offload`)

- Param `offload` **Off / RAM / Disk** (index stored, default Off = before 82; release builds too) in the 6th
  column, now "Motion, Memory" (2 + 2 + 1 rows). On: Precision is set to fp8 and disabled (34: visible, not
  silent); `precisionIndex()` is fp8 whenever offload is on. macOS: disabled, ignored (CUDA only). Not in the cache
  key: RAM/Disk mattes are bit-identical to GPU-only at the same free GPU memory; the decode tiling
  follows free memory, which was never in the key either (worker/CLAUDE.md). Manifest `offload`, `sim_vram_gb`, `sim_ram_gb`.
- `estimateVramNeedOffload` (one formula; the kept wrapper holds little): 3.2 + 0.13 × Mpx·frames + context +
  margin, capped at the GPU-only Unload-on estimate (at HD 145 the VAE decode is the peak: GPU-only with Unload on
  41.3 GB, RAM offload 41.6). 720p 33/73/145 est 9.0/13.9/22.7 vs 8.1/13.2/22.4; HD 13.9/24.7/42.2 vs
  12.7/24.3/41.6. Then at least **the decode planner's floor** (`decodePlannerFreeGB`) + 2.4 held + context:
  upstream refuses a chunk unless this much is free at its start (it budgets the worker's 2× request
  shape); 720p 33/73/145 9.3/12.1/13.6, HD 16.8/22.8/26.1 GB. So a **16 GB card runs 720p × 33 only, HD not at
  all**; 24 GB (est.): HD × 33, 720p × 73. Offload pays most at short chunks (720p 33: 12.5 est vs 24 GB). Auto uses it
  (same rule, longest that fits: with offload every chunk streams all weights each step, so fewer chunks is faster).
- **Host RAM check** (`offload.*`, offload on only): pinned (RAM 34 GB while loading / 27 GB after; Disk 3.5) +
  worker + staged frames and results (8 B per pixel·frame) + max(4 GB, 10 % of RAM) for Flame vs `MemAvailable`
  + a resident worker's `rss_gb`. Over → Yes/No (pinned memory can't be swapped), No cancels.
- **Offer:** GPU-only over budget, CUDA, no Sim VRAM GB → if the offload estimate fits the GPU, RAM (else Disk)
  whose host need fits is offered; Yes sets the node's Offload + fp8 and plans again (the question says so); No
  → the usual "Process anyway?". Never switched on silently.
- **Simulation (diagnostic):** `$LTXAG_SIM_VRAM_GB` / `$LTXAG_SIM_RAM_GB`, else config keys `sim_vram_gb` /
  `sim_ram_gb` (as `log_level`). `vramView`/`ramView`: total = sim, free = sim − what is really used (no GPU →
  an empty card, so CI runs it); defaults, Auto, preflight, the offer use it; logged `SIMULATION ACTIVE` at INFO
  per Process; the worker caps torch too. Not simulated: the host RAM the worker really gets (use
  `MEM_CAP` in `tools/offload_measure.sh`), PCIe and disk speed. System test `offload_sim` (fast tier).
- UNVERIFIED in Flame: layout of the 6th column, disabled Precision display, the offer dialog text.

## macOS platform layer (decisions 64, 65)

`platform_macos.cpp` + `platform_macos_metal.mm`: staging in the per-user temp folder
(`confstr(_CS_DARWIN_USER_TEMP_DIR)`, on disk); `queryVram` = Metal
`recommendedMaxWorkingSetSize` as total, free = min(total, free + inactive pages from
`host_statistics64`), driver = the macOS version; `queryGpuProcesses` empty (no per-process API);
`processName` = `proc_name`; licence in TextEdit (`open -e`). In shared files: `half.h` NEON,
`process.cpp` `pipe`+`FD_CLOEXEC` and `POSIX_SPAWN_CLOEXEC_DEFAULT`, `transport.cpp`
`F_PREALLOCATE` (`F_ALLOCATEALL`) + `ftruncate`, `log.cpp` `pthread_threadid_np` (same id as
Python's `threading.get_native_id`). job.py runs under `ltx_python` (the CLT python3 has no
numpy; Process refuses without it). The plugin should check `xcode-select -p` before launching
setup_helper.py (without the CLT, `/usr/bin/python3` is an install-prompt stub).

## Flame host behaviour (verified on Flame 2027.1 and 2027.2, Rocky Linux 9.7)

- **Every OFX action, render included, runs on Flame's main UI thread** (log tid == pid): never
  run the model in render.
- Flame **renders the current frame as soon as a Batch loads**, and again on every revisit, frame
  change and param change. Fetching frames: ~11 ms per HD float frame, in render and during a
  button press. **32-bit float RGBA**; OFX time starts at 0 (Batch frame 1).
- **Every plugin `setValue` comes straight back as `changedParam`** (reason plugin edit). Reacting
  recursed 10,678 times and crashed Flame. **Rule:** handle only `eChangeUserEdit`, use a
  re-entrancy guard, write labels only when they change (`setIfChanged`).
- Param changes from a **non-action thread** are accepted but applied **lazily, at the next UI
  interaction** (no auto-refresh that way; Status updates appear late).
- **Layout:** params flow into **columns of 5 rows, up to 6 columns per tab**, in definition
  order; **each group starts a column** (long groups repeat the header); **page membership is
  ignored**: a new tab appears only on overflow, named after the next OFX page;
  `kOfxPluginPropParamPageOrder` is unknown, `setPageParamOrder` throws (wrapped); rows per
  control: choice 2, boolean 1, double 1, button 1, file/dir string 2, **plain string 1 with no
  label**, label string 1; text cut at ~30 characters (paths from the left); disabled = greyed.
- `getClipPreferences` → Alpha-only is **ignored** (output stays RGBA: image + matte outputs).
  The node label (`kOfxPropLabel`) can't be changed (the set succeeds, reads return the old one).
- All renders report `interactive=0, sequential=1`: **no final-render signal**.
  `hostIsBackground` (Background Reactor) is unobserved.
- Persistent messages show in the footer; `sendMessage` shows popups; `eMessageQuestion` shows
  Yes/No and returns the answer. Hidden params set in `createInstance` (`initialized`, `nodeId`)
  **are saved with the setup**. `describe` runs once per Flame start; `describeInContext` lazily.
- Batch Render output contains the cached mattes. Killing Flame mid-job: the worker exits (stdin
  EOF / Flame pid gone); stale staging files are swept at the next plugin load.

## Dead ends: don't retry

- A RAM matte cache (lost on Batch reload); C++ OCIO in the shim (superseded by 54).
- `setPageParamOrder`/`kOfxPluginPropParamPageOrder` (threw in `describeInContext`; the plugin
  wouldn't attach); OFX pages as tabs (ignored, three variants; no `kOfxParamPropGroupIsTab` in 1.4);
  renaming the node for progress; `InteractiveRenderStatus` for final renders; Alpha-only output.
- Reacting to plugin-edit `changedParam` (recursion → crash); background-thread param sets to
  refresh the viewer (applied only at the next UI event).
- Preflight counting a resident worker only when its precision matches (refused jobs that fit); a
  flat "+9.4 GB" for a resident transformer (under-estimated HD 145 by 8.6 GB).

## Input Colour Auto / Bypass (decision 76)

- Param `inputColour` (default Bypass; createInstance sets new nodes to Auto), a clip-preferences slave param;
  describe declares OCIO colour management. The old `colourSpace` stays defined but hidden: a saved setup
  with 1-5 becomes Auto once (logged), 0 stays Bypass. "Reset to default" therefore gives Bypass.
- `AlphaGenFactory::entry` runs after the Support library's GetClipPreferences and sets the ACEScg request,
  turning ReplyDefault into OK (out args are read only on OK). The request is refused on the clip descriptor.
- Cache key: Bypass keeps `cs=Bypass`; Auto is `cs=Auto:<delivered tag>`. Old non-Bypass mattes show MATTE
  MISSING after the upgrade (71). Manifest gets `colour` and `colour_tag`.
- GetOutputColourspace is answered: Auto `Rec.1886 Rec.709 - Display`, Bypass `Matte` (OCIO style only).
  Render: Auto converts the ACEScg picture to display (`acescgToDisplay`, marker.h: AP1 -> Rec.709 matrix,
  gamma 2.4, clamped; matches OCIO to 4 decimals) before `overlayPixel`, so the overlay looks the same
  on any clip; Bypass writes the matte to RGB (no picture: the clip's colourspace is unknown and OCIO
  stays out of the shim). A first answer of the output tag alone (Flame test 1) looked converted twice;
  blending the overlay in linear gave a pale pink. Flame converts our output as tagged. VERIFIED (user).
