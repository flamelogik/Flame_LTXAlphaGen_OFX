#include "vram_estimate.h"

#include <algorithm>

namespace ltxag {

namespace {
constexpr double kBaseFp8 = 19.5;
constexpr double kBf16Extra = 17.3;
constexpr double kPerMpxFrame = 0.0718;
constexpr double kPerMpxAboveHD = 0.70;
constexpr double kHDMpx = 1920.0 * 1088.0 / 1e6;
constexpr double kMargin = 1.0;
constexpr double kHeldFp8 = 21.7;   // reserved with the transformer kept (A/B run, HD, frames streamed)
constexpr double kHeldBf16 = 36.8;  // same, bf16 (Flame test 2)
constexpr double kEncodeBase = 1.56;
constexpr double kEncodePerMpxFrame = 0.1088;
constexpr double kContext = 0.7;  // CUDA context, outside torch's numbers
constexpr double kMpsBase = 44.5;  // M1 Ultra fit, see the header
constexpr double kMpsPerMpxFrame = 0.231;
}  // namespace

namespace {
VramNeed padded(int width, int height, int frames, double& mpx) {
  VramNeed n{};
  n.modelW = (std::max(width, 1) + 31) / 32 * 32;
  n.modelH = (std::max(height, 1) + 31) / 32 * 32;
  const int f = std::min(std::max(frames, 1), 145);
  n.modelFrames = f + (8 - (f - 1) % 8) % 8;
  mpx = double(n.modelW) * double(n.modelH) / 1e6;
  return n;
}
// Offload (82): nvidia-smi peaks (context included) 720p 33/73/145 7.7-8.1 / 12.9-13.2 / 22.1-22.4 GB,
// HD 12.7 / 24.3 / 41.6 GB (RAM; Disk within 0.4), streaming wrapper kept. One slope for both sizes
// over-estimates HD 145 by ~2.7 GB; there the VAE decode is the peak (GPU-only with Unload on measured
// 41.3), so the need is capped at the GPU-only, transformer-released estimate.
constexpr double kOffloadBase = 3.2;
constexpr double kOffloadPerMpxFrame = 0.13;
// Upstream's DiffVAE decode planner (`recommended_decode_tiling_config`, diffusion_tiling.py:261) wants
// this much free memory at chunk start or refuses the chunk (`too_large`). The worker asks for 2x width
// and height (stage 1 native) and upstream plans for that 2x shape (4x the budget); when that plan finds
// no tile the worker plans again for the native size (ltx_worker.py Engine.stream, ofx/MEMORY.md), so
// the native plan is the floor. Per model frame count: a + b x native Mpx, an upper bound on a 0.2-8.4
// Mpx grid (tools/vae_planner_floor.py --native, bisected on the CPU; within 0.1 GB).
struct PlannerRow { int frames; double a, b; };
constexpr PlannerRow kPlanner[] = {{9, 3.23, 1.185},  {17, 3.24, 1.330}, {33, 3.24, 1.621},  {49, 3.24, 1.910},
                                   {73, 3.23, 2.346}, {97, 3.24, 2.364}, {121, 3.24, 2.372}, {145, 3.34, 2.736}};
constexpr double kOffloadHeldAtStart = 2.4;  // torch reserved at a chunk's start with the wrapper kept
// Low Memory: peak allocated while denoising under torch caps (RAM offload, fp8, wrapper rebuilt per
// chunk; A/B 2026-12-05, ofx/MEMORY.md): 720p x 33 4.6, HD x 33 8.4 (7.3 under an 8 GB cap), 720p x 73
// 8.3, HD x 73 15.3 GB = a + b x Mpx·frames. Failed: HD x 73 under 12 GB, 720p x 145 under 10, HD x 145
// under 16 (the reference encode). Plus context and margin: 0.5-1.5 GB above every run that worked.
constexpr double kLowBase = 2.72;
constexpr double kLowPerMpxFrame = 0.0825;
constexpr double kLowMargin = 0.5;
}  // namespace

double decodePlannerFreeGB(int width, int height, int frames) {
  double mpx = 0.0;
  const VramNeed n = padded(width, height, frames, mpx);
  for (const PlannerRow& r : kPlanner)
    if (n.modelFrames <= r.frames) return r.a + r.b * mpx;
  return kPlanner[7].a + kPlanner[7].b * mpx;
}

VramNeed estimateVramNeedOffload(int width, int height, int frames, bool lowMemory) {
  double mpx = 0.0;
  VramNeed n = padded(width, height, frames, mpx);
  const double floor = decodePlannerFreeGB(width, height, frames);
  if (lowMemory) {
    // The denoising peak sets the need; the decode plan takes the native floor at most (wrapper released).
    n.gb = kLowBase + kLowPerMpxFrame * mpx * n.modelFrames + kPerMpxAboveHD * std::max(0.0, mpx - kHDMpx) +
           kContext + kLowMargin;
    n.gb = std::max(n.gb, floor + kContext);
    return n;
  }
  n.gb = kOffloadBase + kOffloadPerMpxFrame * mpx * n.modelFrames + kPerMpxAboveHD * std::max(0.0, mpx - kHDMpx) +
         kContext + kMargin;
  n.gb = std::min(n.gb, estimateVramNeed(true, width, height, frames, false).gb);
  // The decode planner's floor with the wrapper held (12/16 GB caps: worker/CLAUDE.md 82).
  n.gb = std::max(n.gb, floor + kOffloadHeldAtStart + kContext);
  return n;
}

VramNeed estimateVramNeed(bool fp8, int width, int height, int frames, bool residentTransformer, bool mps) {
  VramNeed n{};
  n.modelW = (std::max(width, 1) + 31) / 32 * 32;
  n.modelH = (std::max(height, 1) + 31) / 32 * 32;
  const int f = std::min(std::max(frames, 1), 145);
  n.modelFrames = f + (8 - (f - 1) % 8) % 8;
  const double mpx = double(n.modelW) * double(n.modelH) / 1e6;
  if (mps) {
    n.gb = kMpsBase + kMpsPerMpxFrame * mpx * n.modelFrames + kMargin;
    return n;
  }
  n.gb = kBaseFp8 + (fp8 ? 0.0 : kBf16Extra) + kPerMpxFrame * mpx * n.modelFrames +
         kPerMpxAboveHD * std::max(0.0, mpx - kHDMpx) + kMargin;
  if (residentTransformer) {
    const double withHeld = (fp8 ? kHeldFp8 : kHeldBf16) + kEncodeBase + kEncodePerMpxFrame * mpx * n.modelFrames +
                            kContext + kMargin;
    n.gb = std::max(n.gb, withHeld);
  }
  return n;
}

}  // namespace ltxag
