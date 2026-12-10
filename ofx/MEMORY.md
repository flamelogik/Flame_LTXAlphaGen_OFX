# ofx/ — GPU memory: preflight, estimates, Memory tiers

Part of the design notes (root `CLAUDE.md` has the overview and the decision index; `ofx/CLAUDE.md`
the rest of the plugin; the worker side of offload and the measurements are in `worker/CLAUDE.md`).
Code: `src/vram_estimate.*` (estimates), `src/offload.*` (tiers, host RAM, Disk flag, simulation),
`plugin.cpp` (`pickAutoTier`, `chooseChunkSize`, `preflight`).

## Preflight and the GPU-only memory model (decisions 34, 56)

- **56. Warn instead of refusing, record every run, learn locally later.** The estimate comes
  from one 96 GB card, so unseen GPUs may be over- or under-estimated.
  - **Yes/No warning (built):** `sendMessage(eMessageQuestion)`; Yes processes, No cancels; no
    answer → proceed with a footer warning. Shows need vs available (free + LTX worker − reserve); what
    Flame and other apps hold (NVML per process) is logged. Asks only when the need exceeds available by
    more than `kGpuWarnTolerance` (0.5 GB, `gpuMayNotFit`, user 2026-12-05; the tier offer too). A live resident worker's memory always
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

## Memory tiers (decision 82, PROPOSED, built 2026-12-05, branch `feature/offload`)

Replaces the unreleased Offload Off / RAM / Disk dropdown (user, 2026-12-05). Param `memoryTier`
(index stored, default Auto, release builds too), first in the "GPU Memory" column (Memory, Precision,
Unload GPU; `ofx/CLAUDE.md` 37/52):

| Label (UI) | Key | Runs | Why these numbers |
|---|---|---|---|
| Auto (default) | auto | one of the three, picked per Process | |
| Fast (32 GB+) | fast | GPU-only (= before 82), node's precision | fp8 HD × 33 est. 25.5 GB, × 73 31.5 (ran under a 32 GB cap): useful chunks from ~32 GB |
| Balanced (16-32 GB) | balanced | RAM offload, fp8, the wrapper kept for the job (and after it only with Unload off, 55) | est. HD × 33 13.9 (a 16 GB card), × 73 24.7, × 145 42.2: 32 GB is where Fast takes over |
| Low Memory (8-16 GB) | low | RAM offload, fp8, the wrapper kept unless a chunk's decode needs its memory; Disk only as below | ran 720p × 33 at 5.4 GB on the card, HD × 33 under an 8 GB cap (7.6 GB), HD × 73 under 16 (not 12) |

- **Balanced vs Low Memory** differ only in the estimate: Balanced = the fit to uncapped runs (room
  for large decode tiles, nearly GPU-only speed), Low = the least a chunk ran with under torch caps, so Auto
  takes longer chunks on the same card and the decode tiles shrink (HD × 33 decode 5.7 s uncapped, 7.9 under
  12 GB, 11.7 under 8). For both, the worker keeps the streaming wrapper for the whole job (job.py
  `rebuild_transformer` is true only for GPU-only with Unload on, 55; a server ends after an Unload job anyway) and
  releases it for one chunk only when that chunk's decode would not fit next to it
  (`worker/MEMORY.md`, release per chunk). So the 42 GB file is re-read only for such chunks: on a small card
  (8 GB cap, HD 2 × 33: every chunk released, 48.0 / 49.8 s per chunk) and not at 12 GB (built once, 7.2 s, then
  kept: 43.8 / 38.1 s per chunk). Before this, Low always rebuilt per chunk; a machine whose RAM can't cache the
  file next to the 27 GB pinned (~64 GB and less) would re-read it per chunk (cold build 323 s at 0.12 GB/s on the
  test box, ~15 s from NVMe UNVERIFIED). That cost remains, only where the card forces a release. The cold case
  itself was not simulated: it needs the file evicted from the page cache, which the shared test box was
  using (Flame on the same models). In a 64 GB cgroup (`MEM_CAP=64G`, 12 GB cap) the kept wrapper ran the same
  (one build, 43.6 / 38.1 s, RssAnon peak 37.3 GB), but read 0 GB from disk: the file was cached outside it.
- **Auto** (`pickAutoTier`): Fast, Balanced, Low Memory in that order; the first whose GPU estimate fits at the
  chunk size Chunk Size would take (Auto chunking: the longest that fits) and whose host-RAM need fits.
  Nothing fits on the GPU: Low Memory, and the preflight warns or refuses (never silent). Logged per
  tier (`memory auto: ... GPU fits / does not fit, host RAM ...`) and `memory auto -> <label>`. A bf16 node is
  not switched silently (34): Auto runs it as Fast and the preflight offers the tier (Yes: Precision fp8, the
  node stays Auto). Precision is in the cache key, so every run with offload sets the node's Precision to fp8.
- **Explicit tiers:** Balanced / Low Memory set Precision to fp8 and disable it (`precisionIndex()` fp8). Fast
  that doesn't fit: the **offer** (Balanced, else Low Memory, whose GPU and host needs fit); Yes sets the node
  to that tier; No cancels (user, 2026-12-05; it used to go on to "Process anyway?"). macOS: the param is disabled and every tier runs as Fast
  (offload is CUDA only); Auto there = Fast.
- **Disk** (upstream DISK: the bf16 file read every step; cold ~40 min per chunk, worker/CLAUDE.md) is never a
  choice. Low Memory uses it only when the RAM need does not fit **and** Disk is allowed, after a Yes/No that
  gives the time. **Flag:** `$LTXAG_OFFLOAD_DISK` (`1` on, anything else off) wins, else the user-config key
  `offload_disk=1`, else on in dev builds only (`diskOffloadAllowed`; read at each Process, so a change needs
  no Flame restart; `=0` turns it off in a dev build, which the system test uses). Flag off: Low runs RAM and
  the host-RAM check refuses (below). README "Running with little memory" documents it as a last resort
  (user, 2026-12-05; this reverses the earlier "not in README").
- **Saved setups:** the old `offload` param stays defined and hidden; RAM or Disk (1/2) load as Balanced once
  (Disk with a WARN), the old param reset. Save Default writes `memory=<key>`; new nodes take it (21).
- **Per-run overrides** (user, 2026-12-05: stale preferences). A saved or per-node preference stays while the
  hardware can take it; otherwise the plugin overrides it **for this run only**, by two classes:
  - **matte-neutral** (Unload GPU, the kept streaming wrapper, the offload mode, the decode-tile fallback): may
    be overridden per run, logged at INFO and shown in the footer; the param and Save Default are never
    touched. Built for Unload GPU: effective Unload = node Unload || (the plan does not fit with the
    transformer resident but fits without it) (`effectiveUnload`, `chooseChunk` in `offload.*`), in
    `chooseChunkSize`, `pickAutoTier` (Fast with Unload on is tried **before** Balanced: a rebuild per chunk
    costs ~7 s warm) and the preflight (before any offer or warning), for explicit tiers and Auto (an explicit
    Fast that fits only unloaded runs Fast, unloaded, instead of offering offload). Log
    `unload forced on for this run: <tier> fits only without the resident transformer (the node's Unload GPU
    stays off)`; footer "Unload GPU on for this run: ..." (replaced at the next render, as every footer). The
    manifest `unload` carries the run's value (also for the dummy), so job.py asks for per-chunk rebuilds and
    the worker exits after the job; a kept server restarts first (`worker/MEMORY.md`). Offload estimates do
    not depend on Unload, so it is never overridden there.
  - **matte-changing** (Precision, an explicit Chunk Size, Frame Hold, Merge): never overridden silently; the
    existing Yes/No offer or warning. Auto chunking takes the longest size that fits with the node's Unload;
    it does not turn Unload on to get a longer chunk (the plan fits).
- Manifest `memory` (the tier the run used) and `offload`; vramJson `memory`. Not in the cache key: mattes
  only differ where free memory changes the decode tiles, which was never in the key.
- Tests: ctest `offload` (labels, keys, tier → offload, the flag, Balanced/Low estimates against the A/B);
  pytest `test_offload.py` (restart on `rebuild_transformer`, the decode-plan fallback, `release_for_chunk`, the retry without the
  wrapper, job.py's `rebuild_transformer`); system test
  `memory_tiers` (fast tier: Auto picks Fast on 200 GB, Balanced on 16 GB, Low Memory on 10 GB; the bf16
  offer; Fast → Balanced offer, No cancels after one question; host-RAM refusal (no question, no footer) on a
  Balanced/Low node at 16, 28 GB (total) and 44 GB (free now): "Try setting Memory to Auto."; Auto on 12 GB /
  24 GB RAM: the README pointer, nothing staged; Auto at 40 GB (free now): "Close other applications and try
  again."; Low with the flag on (Disk, 32 GB: the time warning, verbatim); Disk + a 4 GB card: both warnings in
  exactly one question; the dialog texts (headline + "(simulated)", the question and Yes/No line last); Save Default; old Offload values; a saved Unload off on a 28 GB card where Fast fits only unloaded,
  explicit Fast and Auto: the log line, the plan and manifest `unload=True`, the node and config unchanged;
  macOS: disabled, runs as Fast). ctest `offload` also covers `effectiveUnload` / `chooseChunk` (a 32 GB
  simulated card, a 96 GB card with Flame holding 40 GB, an idle resident worker, offload) and `ramVerdict`
  (refused above free, ShortTotal above the total; simulated 24/32/48/64 GB machines). pytest
  `test_oslayer.py`: `prefer_oom_kill` (file, error, macOS, the real /proc in a child).
- UNVERIFIED: the Flame UI (GPU Memory column, disabled Precision, dialog texts), a real 8/12/16 GB card (only torch
  caps on a 96 GB card: the CUDA context, the display and PCIe speed of a small card are not simulated).

## Estimates with offload (82)

- **Balanced** (`estimateVramNeedOffload(..., false)`): 3.2 + 0.13 × Mpx·frames + context + margin, capped at the
  GPU-only Unload-on estimate (at HD 145 the VAE decode is the peak: GPU-only 41.3 GB, RAM offload 41.6);
  720p 33/73/145 est 9.0/13.9/22.7 vs 8.1/13.2/22.4 measured uncapped; HD 13.9/24.7/42.2 vs 12.7/24.3/41.6.
  At least the decode floor + 2.4 GB held by the kept wrapper + context.
- **Low Memory** (`..., true`): 2.72 + 0.0825 × Mpx·frames (peak allocated while denoising under caps: 720p × 33
  4.6, HD × 33 8.4 (7.3 under 8 GB), 720p × 73 8.3, HD × 73 15.3) + context + 0.5; at least the floor +
  context. 720p 33 6.5, HD 33 9.6, HD 73 16.5, 720p 145 15.2, HD 145 28.9 GB; above every run that worked by
  0.5-1.5 GB, above the failed caps (HD × 73 at 12, 720p × 145 at 10, HD × 145 at 16: OOM in the reference
  encode, the first big allocation).
- **The decode planner's floor** (`decodePlannerFreeGB`): upstream refuses a chunk unless this much is free at
  its start. It plans for the 2× request (stage 1 native): 720p 33/73/145 9.3/12.1/13.6, HD 16.8/22.8/26.1 GB.
  Since 82 the worker plans again for the native size when that finds no tile (`worker/CLAUDE.md`), so the
  floor is the native plan: a + b × native Mpx per frame count (`tools/vae_planner_floor.py --native`),
  720p 33/73 4.8/5.4, HD 33/73/145 6.6/8.1/9.1 GB. This also helps GPU-only with Unload off on a 48 GB card
  (the kept transformer, ~23 GB, counts against the floor; HD × 73 under a 32 GB cap ran, GPU-only).
- Auto chunk size uses the tier's estimate (longest that fits: with offload every chunk streams all weights
  each step, so fewer chunks is faster).
- **Host RAM check** (`offload.*`, offload on only): pinned (RAM 34.5 GB while loading / 27 GB after; Disk 3.5) +
  worker + staged frames and results (8 B per pixel·frame) + kept for Flame (Balanced max(4 GB, 10 % of RAM);
  Low Memory, RAM and Disk, 0.25 GB: user, 2026-12-05, a last resort for small machines) vs `MemAvailable`
  + a resident worker's `rss_gb`. Auto and the offer only take a tier whose host need fits. **Refusal only**
  (user, 2026-12-05; no Yes/No: pinned memory can't be swapped, so "process anyway" would starve Flame):
  `ramVerdict` need > available = refused (a popup, no footer: Flame showed it as a second dialog; no job, nothing staged; the Disk path against
  its own need); ShortTotal (need > the machine's total, a simulated total counts) says the computer is too
  small, ShortNow says close other applications. Low × 33 needs: HD RAM 39.8 / Disk 8.8 GB, 720p RAM 37.9 /
  Disk 6.9 GB (free RAM must be at least that). HD RAM: refused on 24/32 GB (total) and on 48 GB with 34 free
  (now), fits on 64 GB with 50 free; HD Disk fits from 24 GB (10 free). **Estimate vs measured** (worker side = pinned + worker term, without staging
  and the Flame reserve): 720p × 33 37.4 GB vs RssAnon 36 while loading (worker/MEMORY.md): 1.4 GB (4 %)
  high; HD × 33 39.1 vs ≥ 33.4 anon when the 32 GB cgroup killed it mid-load (a lower bound only); HD × 145
  49.5 vs 42 measured max: 7.5 GB (18 %) high, from the worker term (0.045 GB per Mpx·frame, sized from
  GPU-only runs). Not changed: the error is on the safe side and grows only for long HD chunks.
- **Dialogs** (user, 2026-12-05, after Flame tests): **don't display the logic**: say what doesn't fit, what is
  needed and what is available at most; the logic and the parts stay in the log. Each fits in ~5 lines, so the
  question and the Yes/No line show without scrolling. **One question per Process, asked last.** The refusal is
  an error of its own and wins: "Not enough memory for <Mode> mode" / "It needs about X GB of free RAM. This
  computer has T GB[, F GB of it free right now]." / one hint: a node not on Auto "Try setting Memory to Auto.";
  on Auto, "See "Running with little memory" in the README." (computer too small) or "Close other applications
  and try again." (enough in total); no footer. The rest is collected: one issue = its headline ("This clip may
  not fit in GPU memory" / "Low Memory mode will be very slow here") and one sentence; several = "Warnings
  before processing" and a one-line bullet each; then "Start processing anyway?" / "(Yes = start. No =
  cancel.)". The offer: "This clip may not fit in <Mode> mode" / need, free, "<Alt> needs less and is a bit
  slower." (+ the disk time if Alt reads from disk) / "Switch to <Alt> and process?" / "(Yes = switch and
  process. No = cancel.)" (a bf16 node: "(Yes = switch, set Precision to fp8 on this node and process. ...)",
  PR #4 review: Yes changes the node's Precision for good); it stands alone (only without offload) and after its Yes the re-planned preflight
  does not ask again (`agreed`, logged). OFX cannot relabel Flame's Yes/No (`sendMessage` has no labels,
  ofxsImageEffect.h:1053). With the simulation on, the headline ends "(simulated)". No (abort) returns silently.
- **Worker OOM priority:** the worker writes 1000 to `/proc/self/oom_score_adj` at start (`oslayer.prefer_oom_kill`,
  Linux; one INFO line; macOS untouched). Raising needs no privilege: checked as a normal user on the test box
  (`echo 1000 > /proc/self/oom_score_adj` then read back 1000, kernel 5.14, Rocky 9; pytest does the same).
- **Little host RAM, measured** (2026-12-05, `tools/ram_cgroup_test.py`: a real job.py + resident worker, HD × 33,
  Low, RAM offload, in a user systemd scope `MemoryMax`, `MemorySwapMax=0`, `OOMPolicy=continue`; systemd 252 sets
  `memory.oom.group=1` only for `OOMPolicy=kill` (`man systemd.scope`), read back as 0; kills from `journalctl -k`,
  all `CONSTRAINT_MEMCG`, inside the scope). No thrashing, no pin failure: the kernel OOM-kills the worker while it
  pins the weights, within seconds; job.py reports "failed: the worker process (pid N) ended unexpectedly (signal
  9); see run/worker.out". (a) The worker alone, 32 GB (best case: a 32 GB machine without Flame): killed after
  9 s, anon 33.4 GB. 18 GB (32 minus the ~14 GB Flame and the OS used on the test box): killed after 7 s, anon
  18.8 GB. (b) One 32 GB scope with a ballast that touches its memory (a stand-in for Flame, adj 0) and the worker:
  13 GB ballast: the worker is killed (19.8 GB anon) with adj 1000 **and** with adj reset to 0 (it is the larger
  one either way), the ballast lives. 18 GB ballast: adj 1000 → the worker is killed at 14.6 GB, the ballast
  lives; adj 0 → **the ballast is killed first** (18.9 GB), then the worker anyway 2 s later. So the 1000 decides
  who goes when "Flame" is the larger process. **Not tested: a system-wide OOM** (no cgroup): it would put Flame,
  the user's other processes and the shared test box at risk; the kernel's global OOM killer uses the same
  badness score (RSS + adj), so the worker should go first there too, UNVERIFIED.

## Simulation (82, diagnostic)

`$LTXAG_SIM_VRAM_GB` / `$LTXAG_SIM_RAM_GB`, else config keys `sim_vram_gb` / `sim_ram_gb` (as `log_level`).
`vramView`/`ramView`: total = sim, free = sim − what is really used (no GPU → an empty card, so CI runs it);
defaults, Memory Auto, Auto chunk size, preflight and the offer use it; logged `SIMULATION ACTIVE` at INFO per
Process; the worker caps torch too (`--sim-vram-gb`). Not simulated: the host RAM the worker really gets (use
`MEM_CAP` in `tools/offload_measure.sh`), PCIe and disk speed. The offer is skipped with Sim VRAM GB (dev).
