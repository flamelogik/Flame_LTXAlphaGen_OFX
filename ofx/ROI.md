# ofx/ROI.md: the region of interest (decisions 63, 87)

Part of the design notes (root `CLAUDE.md` has the overview and the decision index; moved out of
`ofx/CLAUDE.md` to keep it under ~250 lines). Code: `src/roi.*` (pure), `src/run_plan.*` (shared with the CLI),
`plugin.cpp` (`computeRoi`, `paramSignature`, `applyRoiLimit`, render), `worker/job.py` (paste-back).

## The alpha as ROI, Fixed (decision 63)

**ROI = the picture's own alpha** (user 2026-10-12; `roi.*`, `computeRoi`). A second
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

## Follow Subject (decision 87, PROPOSED, user 2026-12-26, issue #11)

Why: on a pan the union box (63) grows large and the subject small inside it, and long chunks (>= 60 frames)
came back black at any crop on a real plate, while 33-frame chunks found the subject (a Flame test 2026-12-15). Design agreed with the user before the build (all four recommendations).

- **Param** `roiFollow`, a boolean "Follow Subject" (5th row of the ROI column: a Fixed / Follow choice
  takes 2 rows and the column had 1 left, 37/52). Off = Fixed, byte-identical: `roiSettings` gains `f1` only when
  on, so the key, roiState and manifest of Fixed nodes are unchanged (`test_run_plan`).
- **Path** (`followPath`, roi.h): per-frame alpha bounds (> 0.05) from the same scan (`RoiScan::beginFrame`).
  Size: the largest per-frame box + 2 x margin, >= 512 (or the image), x32, at most the image: one size per run,
  so the staging file, the estimate and the merge are unchanged. Origin: the box centre averaged over 9 frames
  (`kFollowSmooth`, centred; the window shrinks symmetrically at a run's ends, so no lag there), nudged so the
  frame's own box (plus as much margin as fits) stays inside, then clamped to the image: **at an edge the crop
  stops and the subject drifts to the side** (user: drift, no black padding).
- **Empty-alpha frames** (user: skip): not fetched for staging, not processed. Index (80) key
  `emptyAlphaKey()` ("----------------", never a file); render shows a black matte + a message-level footer
  "Empty alpha on this frame (Follow Subject): black matte." (without an index: the frame's own alpha decides).
  The staged frames (`stagedFrames`, with Reverse 84) skip them; a gap splits the run into **segments**, each
  planned on its own (`planSegments`: planChunks per segment, or Auto hold's planAutoChunks on the segment's
  motion), laid end to end in the staged order. frameContributions needs no change: chunks of different
  segments do not overlap, so their frames never blend (`test_run_plan`). One segment = exactly the old plan.
- **Chunks:** Chunk Size Auto takes Quarter (`followChunkMode`): the smallest, so it fits whenever any size
  does; an explicit size is kept. Empty chunks are retried once at half length by job.py (`worker/CLAUDE.md`
  87; config `follow_retry=0` turns it off; manifest `empty_retry` {overlap: the size's base overlap}).
- **Staging:** `CropStager::setOrigin` per frame; motion (Auto hold, 75) is measured on the moving crop, as the
  model sees it (subject-relative); Black Out multiplies by the alpha at the frame's own offset. Memory: the
  preflight, tiers and Auto chunk size see the crop size and the staged frame count (`ofx/MEMORY.md` unchanged).
- **Manifest:** `roi` = [first origin, w, h], `roi_path` [[x,y] per staged frame], `frame_numbers` (the numbers
  the user sees; skipped frames break `first_frame`), `frames` = staged count. job.py pastes each matte at its
  own origin. Multiply Result by ROI stays a render-time product with the source alpha: unchanged.
- **Key:** `|roi=follow<path hash>,w,h,k<mask>` (`followHash`: size + every origin, 31 bits). roiState
  `2,<hash>,0,w,h,k;m64k0f1;<run>` (active 2 = follow; old plugins read it as an unknown state: reprocess).
- **UI text:** ROI field "Follow 512x400" (", 31 empty" or ", frames a-b" with a range). Pending markers only
  for staged frames.
- **CLI** `--roi-follow` (`cli/CLAUDE.md`); **A/B** `tools/follow_ab.py` (Fixed vs Follow at 33/73/145 against a
  reference matte; real-model run pending on a GPU machine).
- Tests: `test_roi` (size, smoothing, edge drift, empty frames, segments), `test_run_plan` (segments, manifest
  bytes), `test_job` (paste-back per frame, split/join, retry found / still empty), `test_cli` (disc pan end to
  end, Black Out, the retry on one resident server), systest `follow`.
- UNVERIFIED in Flame: the 5-row ROI column layout, the footer, how the model likes a moving crop (camera-like
  motion in the crop; the smoothing is meant to avoid shake), the real-model gain on the real plate (A/B).
