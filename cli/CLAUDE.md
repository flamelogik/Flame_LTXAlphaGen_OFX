# cli/ — ltxag-run, the headless front end

Part of the design notes (root `CLAUDE.md` has the overview and the decision index). Status: PROPOSED
(agent-built 2026-12-25; real model on Rocky 9: 512x512x33 bf16 matte error 0.0045 and a clean SIGTERM
mid-denoise, 2026-12-25; the Follow A/B and its re-run through `tools/follow_ab.py`, 2026-12-26/27).

## What and why

A command-line tool that gives **the same mattes as the plugin's Process for the same settings**, for
pipeline runners (Linux GPU machines, Rocky 9) that have no Flame. It is not a port: it is built from the
plugin's own C++ planning code and drives the same `worker/job.py`, so a change to the plan, the estimate,
the ROI, Black Out, Auto hold or Merge reaches both.

- Installed in the bundle: `<bundle>/Contents/Resources/bin/ltxag-run` (CMake target `ltxag_run`, built to
  `<build>/bin/ltxag-run` and copied by `bundle_resources`; `package_release.sh` checks its glibc like the
  `.ofx`). It finds its worker scripts from its own path (`/proc/self/exe`, macOS `_NSGetExecutablePath`):
  `Resources/worker/`, `Resources/helper/model_manifest.json`, `Resources/licence.txt`.
- Full usage: `ltxag-run --help` (the text is in `cli/ltxag_run.cpp` `kHelp`).

## Shared code (`ofx/src/run_plan.*`)

Factored out of `plugin.cpp` (the plugin now calls it; behaviour unchanged, `test_run_plan` compares the
manifest and staging rows with the old inline code):
- `MemoryProbe` (live GPU/RAM views + the resident worker's memory; plugin: Flame user's socket, CLI: its
  own), `runDefaults` (decisions 21/32/34: reserve 5 % of free, bf16 only if HD 145 fits), `chooseChunkSize`,
  `hostRamFits`, `offloadFor`, `pickAutoTier`, `planRun` (the plugin's `plan()` lambda), `checkPreflight`
  (all numbers and logging of the preflight; the plugin keeps only its dialogs) and `preflightJson`,
  `roiFromScan`, `CropStager` (one staged row: crop, motion before Black Out, Black Out, halves),
  `manifestJson`, `effectivePrecisionName` (68), small JSON/file helpers, `residentWorkerGBAt`.
- Also: `loadUserConfigFrom(path)` (user_config), `setLogDir` / `logConfigureWith` (log).

## A run, step by step (`runJob`)

1. Parse; relative paths are made absolute once (nothing later depends on the cwd). `--state-dir` must be
   absolute and short enough for a Unix socket (`<state>/run/worker.sock` < 100 bytes).
2. State folder: `logs/` (the one log, C++ and Python), `run/` (resident worker socket, `.json`, `.lock`,
   `worker.out`, `refresh/`), `staging/`, `cache/<job>/` (the run's private matte cache, removed at the end),
   `home/` (HOME and the torch/Triton/CUDA caches of the children), `ltxag-run.lock` (one run per folder:
   a second one is refused, exit 3).
3. Config: `--config` in the plugin's `config.conf` format (`model_dir`, `ltx_python`, `licence_accepted`,
   `licence_hash`, `cache_dir`, `runtime_commit`, `precision`, `headroom_gb`, `memory`, `log_level`,
   `offload_disk`, `sim_*`); `--model-dir`, `--ltx-python`, `--embeddings`, `--ocio-config`, `--job-python`
   override. Real model: the release-build gate (licence hash of the bundle's `licence.txt`, `ltx_python`
   exists, `model_dir/diffusion_models` exists) plus the prompt cache (`--embeddings`, else
   `<cache_dir>/prompt-empty.safetensors`; no default under HOME). `--dummy` needs none of it.
4. Input `--in`: LTXA (`transport.h` header, C = 3 or 4, rows top-down, size checked). Outputs are checked
   before anything runs (exit 4 unless `--overwrite`).
5. Pass 1 over the file: SHA-256 (`cli/sha256.h`) and, with `--roi alpha` and RGBA, the plugin's `RoiScan`
   → `roiFromScan` (opaque alpha = no ROI; empty alpha = exit 2). `--roi X,Y,W,H` = the bounds of the
   subject, grown like the alpha's bounds (margin, 512 min side, ×32, slid inside). 6K refused (72, exit 3).
6. `planMemory` = the plugin's `process()` from the crop to the preflight, with **Unload GPU always on**.
   Refusal (exit 3) wherever the plugin would ask Yes/No or refuse: host RAM short (82), Disk offload (slow),
   GPU may not fit (> 0.5 GB over), the tier-switch offer (it changes the matte: fp8). The matte-neutral
   per-run overrides of 82 stay as in the plugin (Unload is on anyway).
7. Pass 2: staging with `CropStager` + `MotionAnalyzer`; Auto hold plans its chunks from the motion
   (`planAutoChunks`) as the plugin does. Keys: one per frame of this run (`matteKey(frame, run)`), so the
   plugin's "identical frame shares a matte" approximation does not apply.
8. Manifest (`manifestJson`): `node_id` "cli", `flame_pid` = the CLI's pid (the resident server exits when
   the CLI is gone), `unload` true, `worker_socket` in the state folder, `seed`, `ocio_config`.
9. `job.py <manifest> --no-ui --events` as a child in its own process group (`WorkerProcess`); its
   `ltxag ...` lines are forwarded (stage, step, chunk_done, progress), `ltxag vram` is kept for the record,
   anything else goes to stderr.
10. Export: `worker/cli_export.py` (numpy, zlib, struct; no OpenCV) under job.py's python writes into
    `<out>/.ltxag-run-<job>/`; the CLI then renames into place (a cancel before that leaves no output).
    `--limit` (Multiply Result by ROI) = matte × the input alpha, as the plugin does at render, only with
    an ROI. `empty_frames` = matte max < 0.05.
11. Cleanup and `reapAll`: the CLI is a Linux child subreaper (`PR_SET_CHILD_SUBREAPER`), so job.py's
    resident server (own session) stays its descendant; it waits for children (60 s after a done run: the
    server exits by itself after an Unload job), then SIGKILLs their groups. Also the pid in
    `worker.sock.json` (macOS has no subreaper).

- `--reverse` (decision 84): pass 2 reads the LTXA frames last to first (`stagedOffset`), the manifest gets the
  keys in staged order plus `reverse` and `first_frame` (= `--first`, for job.py's frame numbers); outputs keep
  their plate numbers; the record's `chunks` are in the model's order; `settings.direction` forward|reverse.
- `--roi-follow` (decision 87, needs `--roi alpha` and RGBA): the plugin's Follow Subject (`followPath`,
  `stagedFrames`, `planSegments`, the manifest's `roi_path` / `frame_numbers` / `empty_retry`; config
  `follow_retry=0` turns the retry off). Record: `settings.roi_follow`, `roi` = {follow, w, h, path [[x,y] or
  null per frame]}, `skipped_frames` (plate numbers, exported black), `retried_chunks` [[n, first, last, found]];
  the plan line says `roi=follow:WxH`. A/B against a reference: `tools/follow_ab.py`.
- No `--range` (decision 85 is the plugin's Range In / Out): the runner writes only the frames it wants into
  the LTXA file, which is the same and keeps the contract small.

## Python changes (plugin behaviour unchanged when unset)

- `ltxag_worker/log.py`: `$LTXAG_STATE_DIR` → `<state>/logs/ltx-alphagen.log`; `$LTXAG_CONFIG` names the
  config; with the state dir and no `$LTXAG_CONFIG` there is no config (never `~/.config`).
- `job.py`: `--events` (machine lines on stdout; SIGTERM/SIGINT = Cancel through `Progress.stop`, with the
  usual cleanup and `killpg` of the worker), `Tracker.eta()`, `REFRESH_DIR` under the state dir, no refresh
  marker when the state dir is set.
- `worker/cli_export.py` (new, in the bundle).

## Headless differences from Flame

- No windows (job.py `--no-ui`, no preparing window), no Flame hook, no refresh marker, no matte index (80),
  no pending markers in the user's cache: the cache is private to the run and deleted after the export.
- Refusal (exit 3) instead of every Yes/No question; the tier switch is never accepted automatically.
- Its own resident worker in the state folder, always unloaded at the end (the plugin's Unload GPU per
  node does not exist); `flame_pid` = the CLI.
- Staging in `<state>/staging` (the plugin uses `/dev/shm`); the host-RAM estimate still counts staging as
  RAM, as for the plugin (conservative on disk).
- Input Colour Auto cannot ask a host: `--colour-tag` says what the frames are in (default ACEScg, what the
  plugin requests from Flame). Bypass sends no tag.
- **Nothing under `$HOME`** (requirement, 2026-12-25: it may run as another user reading someone else's
  install): every path comes from the flags, `--config` or `--state-dir`; children get `HOME=<state>/home`,
  `XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH` under it. The OCIO config
  is `--ocio-config`, else `$OCIO`, else Flame's ACES 2.0 config under `/opt/Autodesk` (worker default).

## Contract (with the pipeline runner; keep names)

- Exit codes 0 done, 1 failed, 2 usage/bad input/setup, 3 refused, 4 output exists, 143 cancelled.
- stdout: `ltxag plan chunks= frames= roi=`, `ltxag stage|step|chunk_done|progress|error`; the last line is
  the JSON record (also `--result FILE`): tool, version, git, runtime_commit, model_files, settings (Auto
  resolved), plan, chunks [[start,len,hold]], roi, chunk_seconds, total_seconds, empty_frames, plate_first,
  plate_last, input_sha256, outputs, gpu {name, driver, vram_total_gb, vram_peak_gb, torch_peak_reserved_gb},
  empty_chunks [[chunk number, first, last plate frame]] (86; [] = none; stderr also gets job.py's warning),
  retried_chunks, skipped_frames (87; [] = none),
  state done|failed|cancelled|refused, message, exit_code.
- `--estimate`: exactly `{plan, need_gb, available_gb, fits, ram_need_gb}`; no state written, no model.
  With Auto hold `plan.chunks` is null (planned from motion while staging).
- Formats: `matte` = LTXM + float16 (the cache's own file), `png16` = 16-bit grey, `exr` = OpenEXR 2 scanline,
  one HALF channel `A`, NO_COMPRESSION (checked with the OpenEXR 3.5.5 Python module).

## Tests

- ctest `run_plan` (`cli/tests/test_run_plan.cpp`): manifest and staging rows equal the plugin's former
  inline code; `--estimate` equals the shared code's plan for 9 memory/size cases (fixed GPU/RAM numbers).
- ctest `cli` (`cli/tests/test_cli.py`, WORKER_TEST_PYTHON): help/version, usage errors, bad input,
  estimate keys, `--reverse` (84), an empty chunk (86), `--roi-follow` (87: the matte where the disc is in every
  frame, skipped frames, Black Out; the retry on the fake server, one server for both requests), `follow_ab.py
  --dummy`, dummy end to end (matte = the dummy's luminance, ROI, sha256, record), png16/exr + `--limit`,
  overwrite refusal, memory refusal, worker failure, HOME missing / unreadable / stays empty, SIGTERM with the
  dummy and with a fake resident server (`cli/tests/fake_server.py`, `$LTXAG_TEST_WORKER`): exit 143,
  nothing survives, no outputs.
- Test hooks (not for users): `$LTXAG_TEST_VRAM_GB=free,total`, `$LTXAG_TEST_RAM_GB=available,total`,
  `$LTXAG_TEST_WORKER=<server script>`. **Kept in release builds on purpose** (user, 2026-12-30, after the PR #14
  review): `package_release.sh` (and so the release CI) runs ctest on the release binary, and the `cli` and
  `run_plan` tests need them (fixed memory numbers, the fake worker). `LTXAG_TEST_VRAM_GB` can claim a bigger GPU
  than there is, so it switches the memory check off; environment variables are the operator's, as for the
  plugin's `LTXAG_SIM_*`. Never set them on a production machine.

## Open / UNVERIFIED

- **macOS: not shipped (user, 2026-12-27).** CMake builds the CLI and its tests only off Apple (`LTXAG_CLI`).
  On a Mac (M1 Ultra) it built and planned with the MPS model, but its tests assume CUDA: `test_run_plan`'s replay uses
  `fakeProbe` with mps false, `test_cli`'s fake 48 GB GPU is below the MPS model's ~45 GB need (refused), and
  the SIGTERM tests read `/proc`. To port: mps-aware replay and fake GPU sizes, `ps` instead of `/proc`, then
  a real-model run and a mid-job SIGTERM on a Mac (no subreaper; MPS work runs on ~20 s after a kill). The
  README invites interest via an issue.
- `--roi X,Y,W,H` meaning (bounds grown like the alpha's, not an exact crop): to be confirmed.
- Licence (user, 2026-12-30): the gate passes on the acceptance in the `--config` file, also another user's (the
  person who ran Setup accepts for the studio); the README's Command line section says so.
- A stale `<state>/run/worker.sock*` (a killed server cannot remove it) is deleted right after taking
  `ltxag-run.lock`: our worker never outlives a run (review of PR #14; `test_stale_worker_record_ignored`).
