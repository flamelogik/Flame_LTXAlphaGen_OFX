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
// and height (stage 1 native), and the planner budgets that 2x shape. Per model frame count: a + b x
// native Mpx, an upper bound on a 0.2-8.4 native Mpx grid (planner bisected on the CPU, worker/CLAUDE.md 82;
// within 0.1 GB, 73 frames up to 1.3 GB over). Longer counts in between take the next row.
struct PlannerRow { int frames; double a, b; };
constexpr PlannerRow kPlanner[] = {{9, 3.24, 4.74},  {17, 3.25, 5.32}, {33, 3.24, 6.49},  {49, 3.24, 7.65},
                                   {73, 4.59, 9.02}, {97, 3.23, 9.46}, {121, 3.25, 9.49}, {145, 3.36, 10.91}};
constexpr double kOffloadHeldAtStart = 2.4;  // torch reserved at a chunk's start with the wrapper kept
}  // namespace

double decodePlannerFreeGB(int width, int height, int frames) {
  double mpx = 0.0;
  const VramNeed n = padded(width, height, frames, mpx);
  for (const PlannerRow& r : kPlanner)
    if (n.modelFrames <= r.frames) return r.a + r.b * mpx;
  return kPlanner[7].a + kPlanner[7].b * mpx;
}

VramNeed estimateVramNeedOffload(int width, int height, int frames) {
  double mpx = 0.0;
  VramNeed n = padded(width, height, frames, mpx);
  n.gb = kOffloadBase + kOffloadPerMpxFrame * mpx * n.modelFrames + kPerMpxAboveHD * std::max(0.0, mpx - kHDMpx) +
         kContext + kMargin;
  n.gb = std::min(n.gb, estimateVramNeed(true, width, height, frames, false).gb);
  // The decode planner's floor dominates on small cards (12/16 GB caps: worker/CLAUDE.md 82).
  n.gb = std::max(n.gb, decodePlannerFreeGB(width, height, frames) + kOffloadHeldAtStart + kContext);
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
