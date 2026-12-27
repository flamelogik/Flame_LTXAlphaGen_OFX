# Changelog

What changed in each release of LTX Alpha Gen for Flame, newest first. Downloads, checksums and
the hardware test results are on the [releases page](https://github.com/flamelogik/Flame_LTXAlphaGen_OFX/releases).
To upgrade: quit Flame, run `install.sh` from the new package, start Flame. Your models, settings
and cached mattes are kept unless a release says otherwise.

## 1.2.0 (unreleased)

- **Command line: `ltxag-run`** (Linux), in the bundle at `Contents/Resources/bin/ltxag-run`. It makes
  the same mattes as Process from a frame file, without Flame: for render nodes, pipeline scripts and
  automation. Same settings and defaults as a new node, EXR / PNG / matte output, a JSON record per run,
  clean cancel on SIGTERM, and it refuses instead of asking where the node would ask a question.
  See "Command line" in the README; `ltxag-run --help` lists every option. Not in the macOS package
  (the README says why; tell us in an issue if you need it on a Mac).
- **Follow Subject** (ROI column, issue #11): for subjects that move across the frame. The crop moves
  with the alpha matte instead of covering it over the whole clip, so the model sees the subject large.
  Frames with an empty alpha are skipped and get a black matte. In this mode Chunk Size Auto uses
  33-frame chunks, and a chunk that comes back empty is retried once at half length; the footer says
  `Chunk 2 (frames 1037-1069) came back empty; retried at half length: found` (or `still empty`).
  The faint glow the model leaves along the crop's edges is removed. Off by default: existing nodes
  are unchanged. `ltxag-run --roi-follow` does the same.
- **Range In** / **Range Out** (Frames column, issue #8): process only part of the clip. Frames are
  counted from 1 at the clip's first frame; 0 means from the start / to the end, so existing nodes
  process the whole clip as before. Only the range is read, so the ROI crop and the Auto Frame Hold
  are measured over it. Frames outside the range get a black matte. Frames that a widened range adds
  have no matte until the next Process, and their render fails, so a Write File cannot write them.
- **Reverse** (Frames column, issue #9): runs the clip backwards through the model, last frame first.
  Use it when the subject is clearest at the end of the shot. Each frame keeps its own matte.
- **Empty-chunk warning**: when the model returns an all-black matte for a whole chunk (a small,
  hidden or departing subject), the job still finishes, but the Status says so
  (`Done: 160 frames, 1 empty chunk`) and the node's footer names the chunk and its frames, with
  what to try.
- **Frames still processing fail their render** (issue #7). Flame keeps every finished render, so a
  `PROCESSING` frame could end up in a Write File started right after a job. Now a render or Write
  File during a job stops with "Plugin rendering failed"; start it once the job has finished.
- **Show Marker is off by default.** Frames without a matte are plain black instead of striped with a
  caption; the footer still says why, and frames with a missing or failed matte still fail the render.
  `SETUP REQUIRED` always shows. Turn Show Marker on for the captions.
- The column that held Frame Hold is now called **Frames**.

## 1.1.1 (2026-12-26)

- Fixes a fresh Linux install, which failed in Setup's Download with "Hash mismatch for
  `torchaudio==2.11.1+cu132`": PyTorch replaced that wheel on its download server, so the
  checksum in our runtime lockfile no longer matched (#12). Same package versions as 1.1.0.
  Existing installs are not affected and need no update.
- If a package changes on its server again, Setup now says so in plain words instead of uv's
  error, and a daily check warns the maintainers.

## 1.1.0 (2026-12-10)

- **Memory** setting (GPU Memory column) for NVIDIA cards with less memory: `Auto` (default),
  `Fast (32 GB+)`, `Balanced (16-32 GB)` and `Low Memory (8-16 GB)`. Balanced and Low Memory keep
  the model's weights in the computer's RAM and stream them to the GPU; they run fp8. Auto uses
  Fast whenever the clip fits. On a Mac the setting is greyed out. See "Memory" in the README.
- The memory check before each job gives one plain question at most. If only Balanced or Low
  Memory fits, it offers the switch; on a bf16 node, saying Yes also sets Precision to fp8.
- A Balanced or Low Memory job that would need more RAM than is free is refused before it starts.
- A last-resort mode that reads the weights from disk, off by default (README, "Running with
  little memory").
- The Flame Python hook no longer polls from Flame's idle loop: it watches for finished jobs on a
  background thread. This fixes a hesitation in Flame's viewer when zooming or drawing masks,
  reported on macOS.
- A worker left in a half-exited state no longer blocks later jobs.
- The first tab is laid out in six columns; the Advanced settings moved to the Setup tab.

## 1.0.1 (2026-11-17)

- A processed node keeps its mattes when an upstream node does not reproduce its pixels exactly
  (for example a denoise), so exports no longer stop with MATTE MISSING. If the source has
  changed visibly since Process, the footer says so (#1).
- A progress window with Cancel opens as soon as you press Process, while the clip is read.
- Only one Process runs at a time; a second press while a job runs is refused with a message.

## 1.0.0 (2026-10-27)

- **Input Colour** is now `Auto` or `Bypass`. Auto asks Flame for the clip in ACEScg and converts
  it for the model, whatever the clip's colour space; new nodes use Auto. The image output shows
  the picture in Rec.709 display with the matte overlay. Nodes saved with the old dropdown are
  moved to Auto once.
- Release packages are now built, tested and published by GitHub Actions, and verified on real
  hardware before they are marked as the latest release.

## 0.2.1 (2026-10-17)

- **Frame Hold** (new Motion column): `2x`, `4x` and `8x` repeat each frame inside the model, so
  edges stay sharp and steady in fast motion. `Auto` measures the motion and holds only the
  chunks that need it. Costs processing time on held chunks.

## 0.2 (2026-10-14)

- Missing mattes are shown, not passed through: once a node has been processed, a frame without
  its matte shows MATTE MISSING (or FAILED / CANCELLED) on both outputs and the render fails. A
  never-processed node passes its source through, with "Not processed" in the footer.
- Process refuses frames or regions of interest 6K and larger with a clear message.

## 0.1.5 (2026-10-13)

- Faster on M1-family Macs: where it helps, Setup makes an fp16 copy of the main model and the
  plugin uses it (an M1 Ultra test went from 288 s to 169 s). Press Download again once to get it.

## 0.1.4 (2026-10-13)

- macOS on Apple Silicon (bf16, much slower than a large NVIDIA card).
- Setup can link to model files you already have instead of copying them.

## 0.1.3 (2026-10-12)

- **Chunk Size** (`Auto`, `Full`, `Half`, `Quarter`), **Merge** (`Smooth` or `Flow Warp`) and a
  region of interest taken from the picture's alpha (**ROI**), with ROI Margin, Black Out Outside
  ROI and Multiply Result by ROI.

## 0.1.2 (2026-10-12)

- Setup installs its own Python and checks for a C compiler, so it no longer depends on the
  system Python's development files.

## 0.1.1 (2026-10-11)

- First public release: alpha mattes from an RGB clip with Lightricks' LTX-2.5 Alpha Gen IC-LoRA,
  on NVIDIA GPUs under Rocky Linux 9. Guided Setup, input colour conversion, bf16 or fp8, a GPU
  memory check, a progress window with Cancel, a disk cache, and automatic viewer refresh.
- SETUP REQUIRED shows on both outputs until Setup is done.
