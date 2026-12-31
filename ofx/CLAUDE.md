# ofx/ — the C++ plugin

Part of the design notes (root `CLAUDE.md` has the overview and the decision index).

## Source files

- `src/plugin.cpp`: the effect (params, layout, gate, preflight dialogs, Process, render, defaults,
  Collect Logs, job and setup watchers). `run_plan.*` (decision 83): the planning, preflight checks, ROI,
  staging rows and manifest, shared with the `ltxag-run` CLI (`cli/`). `chunk_plan.*`: planner, crossfade weights, Chunk Size
  table, Auto hold plan (75). `motion.*`: motion per staged frame (75, pure). `roi.*`: ROI scan,
  box math and the Follow path (pure; `ROI.md`). `cache.*`: keys, reads (mtime refresh), pending
  markers, purges, age+LRU sweep, stale staging sweep.
- `src/transport.*`: staged frame files, written with `write()`, never mmap (no SIGBUS in Flame).
- `src/process.*`: `posix_spawn` in its own process group with a cleaned env (strips `PYTHON*`,
  `LD_LIBRARY_PATH`, `LD_PRELOAD`, `HF_TOKEN`; macOS also `DYLD_*`); detached launch via `sh &`.
- `src/vram_estimate.*`: the memory model (decisions 34/56; offload 82). `src/offload.*`: Memory tiers, host-RAM
  need, the Disk flag and the memory simulation (82, pure). Design: `MEMORY.md`. `src/log.*`, `env_info.*`,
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

- **37/52.** Layout follows Flame's rules (below). Tab 1, exactly 6 columns (user, 2026-12-05):
  Alpha Gen (Input Colour, Process, Status, Show Marker: 5 rows) | GPU Memory (Memory, Precision,
  Unload GPU: 5; Memory defined first) | Chunking (Chunk Size, Merge: 4) | Frames (group `grpMotion`, labelled "Frames" since 85: Frame
  Hold, Reverse, Range In, Range Out: 5) |
  ROI (Alpha) (5 with Follow Subject, 87) | Cache (5). So the Setup page's groups overflow to tab 2, which Flame names
  "Setup" after the 2nd OFX page: Advanced (VRAM Reserve, Save Default, the Version label
  "x.y.z (git hash)", so a Flame test shows which build is loaded: 3 rows) | Licence | Models |
  Support. Group ids `grpGpu` and `grpAdvanced` are new (`grpPerf` is gone, `grpMotion` kept);
  param names unchanged. Layout with 84/85/87 checked in Flame 2027.2 on the dev box (user, 2026-12-27: "UI looks good").
- **41.** Plain string fields get a caption label above them ("Token used HH:MM, not stored").
- **44.** Frames without a matte show a faint "no media"-style marker in the matte output: stripes
  at 0.08, caption at 0.30. **89 (user, 2026-12-27): Show Marker is off by default** and governs every
  caption except SETUP REQUIRED (always drawn, both outputs, 59). Off: plain black matte, plain source on
  the image output; failing frames (71 MATTE MISSING / FAILED / CANCELLED, 85 NOT PROCESSED, 88 PROCESSING)
  still fail the render and keep their footer (user chose: keep failing). On: as before, the 71/85 failures
  also on the image output. Before 89 SETUP REQUIRED was hidden with the marker off (a gap against 59).
  Saved nodes that stored the old default keep the marker on; ones at the default switch off (UNVERIFIED
  which Flame stores). Systest: `create_instance` (default), `gate`, `process` (MATTE MISSING with it off).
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
- **88. A frame still processing fails the render** (PROPOSED, user 2026-12-27, issue #7). Flame keeps every
  successful render in its own cache, so a PROCESSING marker served as a success stayed there: a Write File right
  after the job (a production machine, 2026-12-11) wrote it for the frames the hook's refresh doesn't touch (it steps only the
  current frame). People scrub a new matte and so ask again, but a re-render after an upstream change, a pipeline
  or an MCP render may not (user). Now render draws the PROCESSING marker as before (Show Marker respected, image =
  plain source), sets a warning-level footer and throws `kOfxStatFailed`. Flame test (probe build, the dev box,
  2026-12-27, dummy worker, 40 frames): no frame kept, the viewer asked again every ~5 s, the result showed after
  the job, the hook's refresh as before. 1.2.0 build, real model: a Write File started during the job stopped on
  frame 1 ("Plugin rendering failed", nothing written); after the job it wrote all frames. UNVERIFIED: long jobs
  (does Flame keep asking), playback, Batch Render, macOS. The hook (49) stays: it shows
  the matte when the job ends without a step by hand. Systest `process` checks the failed status and the level.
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
  footer "Source changed since Process" (WARN once per run). Missing file: PROCESSING and 71 as before;
  a frame outside the index (the range or the clip grew, 85): NOT PROCESSED marker, render failed (as 71). No index (old caches, Purge All): the exact lookup, unchanged. **Copies
  keep referencing the same results; reprocessing a copy gives it its own run** (changes 71's duplicate
  error). Purge Cache (node) deletes by the index without fetching frames (the old fetch path remains
  as the fallback); purging one of two nodes sharing a run removes both's mattes. Indexes age out with
  the 30-day sweep (not in the 50 GB cap), Purge All removes them. UNVERIFIED in Flame and with
  Neat Video: whether its variation stays under 0.05 (DEBUG logs the difference per frame).
- **86. Empty-chunk warning** (PROPOSED, 2026-12-26; job.py side in `worker/CLAUDE.md`): the watcher's Status
  "Done: N frames, 1 empty chunk" (`emptyChunkCount`, run_plan.h); render shows job.py's `warning` as the
  footer (warning level) on frames served from the node's current run index, when nothing else is to be said
  (`runWarning`: `jobs/<run>.json`, re-read while running, then kept). UNVERIFIED in Flame: the footer text
  length Flame shows.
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
- **84. Reverse** (PROPOSED, user 2026-12-26, issue #9): boolean `reverse` (a choice needs 2 rows; the column
  also holds Range In / Out). Staged position s holds frame `stagedOffset(s, n, rev)` (run_plan.h): chunks,
  contributions, motion (Auto hold) and the manifest's `frame_keys` in staged order; index and pending markers
  in frame order, so render is unchanged. Key `|dir=rev` (Forward = the old key); manifest `reverse` only when
  on. Fetch speed backwards in Flame UNVERIFIED. Systest `reverse`, CLI `--reverse`.
- **85. Range In / Range Out** (PROPOSED, user 2026-12-26, issue #8: black outside, two int fields): counted
  from 1 at the clip's first frame (= Flame's Batch frame when the Batch starts at 1: OFX time 0 = frame 1;
  other start frames UNVERIFIED); 0 = from the start / to the end (no switch: no row left; new nodes as before).
  `resolveRange` (run_plan.h) clamps; In after Out or after the clip = an error before anything is read. Only
  the range is fetched, ROI-scanned, motion-analysed, staged and processed; the index (80) records it. Render:
  outside the current range = black matte (image = plain source), a message-level footer; inside but outside
  the run's index (range grew) = NOT PROCESSED marker on both outputs and a failed render, as 71 (user,
  2026-12-26: a marker frame must not be written or cached as a result); narrowing needs no Process. Flame 2027.2
  (2026-12-27): a Write File with frames outside the range wrote them black; after widening without Process it
  stopped on frame 1, nothing written. Not in the key
  (like Chunk Size). Another range = a new run using only its mattes (older ones age out, not deleted).
  Status / ROI field show "frames a-b" (may be cut at four-digit numbers). No CLI flag. Systest `range`.
- **62.** Merge: **Smooth** (default) = crossfade weights shaped by smoothstep
  (`frameContributions(..., smooth)`), computed here; **Flow Warp** is done by job.py
  (`worker/CLAUDE.md`). Not in the cache key.
- **ROI** (63 the alpha as ROI, Black Out, Multiply Result by ROI, the key; 87 Follow Subject): moved to
  `ofx/ROI.md`.
- **Limits:** Process stages and reprocesses the **whole clip** or its Range In / Out (85) (~12.5 MB per HD
  frame staged).

## Preflight, the memory model and the Memory tiers (decisions 34, 56, 82)

Moved to `ofx/MEMORY.md`: the preflight and Yes/No warning (56), the VRAM estimate and its
measurements, MPS memory, weight offload and the Memory dropdown (82), the Disk flag, the simulation.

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
