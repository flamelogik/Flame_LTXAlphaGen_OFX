// Region of interest from the source's own alpha (decision 63). Pure functions, no OFX.
// The box is the union of the alpha matte over the whole clip, grown by a margin, grown again to a
// minimum size, and rounded up to a multiple of 32; the model then sees only that crop.
#pragma once

#include <climits>
#include <vector>

namespace ltxag {

constexpr float kRoiThreshold = 0.05f;  // matte value above which a pixel counts as inside
constexpr int kRoiMinMargin = 32;       // pixels of context around the matte, at least
constexpr int kRoiMinSide = 512;        // smallest crop side (the model is poor on tiny frames)
constexpr int kRoiMultiple = 32;        // crop sides are multiples of this (or the image side)

struct RoiBounds {
  int x0 = INT_MAX, y0 = INT_MAX, x1 = -1, y1 = -1;  // inclusive, top-down rows
  bool any() const { return x1 >= 0; }
  void include(int x, int y);
};

// Union bounds of the pixels whose alpha is above the threshold, and whether the alpha is a
// matte at all (any value below 0.99), over every row added.
struct RoiScan {
  RoiBounds alpha;
  bool alphaVaries = false;
  // Per-frame bounds (Follow subject, 87): beginFrame() before a frame's rows starts a new entry.
  std::vector<RoiBounds> frames;
  void beginFrame() { frames.emplace_back(); }
  // One image row of interleaved floats (comps 3 or 4; 3 has no alpha), y top-down.
  void addRow(const float* px, int comps, int w, int y);
};

// A row of alpha values (0..1); 1 where the image has no alpha.
void roiRowAlpha(const float* px, int comps, int w, float* out);

struct RoiBox {
  int x, y, w, h;  // top-down, inside the image
};

// bounds must be non-empty. Result lies inside [0,imgW) x [0,imgH); sides are multiples of 32
// unless that would exceed the image.
RoiBox expandRoi(const RoiBounds& bounds, int margin, int imgW, int imgH);

// Decision 87, Follow subject: a crop of one size for the whole run that moves with the alpha. Size = the
// largest per-frame box + the margin on each side, >= 512, x32, at most the image. Position: the box centre
// averaged over kFollowSmooth frames (centred, the window shrinks at a run's ends so it never lags), nudged so
// the frame's own box (and as much margin as fits) stays inside, then clamped inside the image: at an edge the
// crop stops and the subject drifts out to the side (no padding). Frames with an empty alpha get no crop.
constexpr int kFollowSmooth = 9;
struct FollowPath {
  int w = 0, h = 0;                // crop size
  std::vector<int> x, y;           // per frame: crop origin, top-down (-1 for an empty frame)
  std::vector<char> empty;         // per frame: nothing above kRoiThreshold
  int emptyCount() const;
};
// perFrame[f]: frame f's alpha bounds. False if every frame is empty (no crop at all).
bool followPath(const std::vector<RoiBounds>& perFrame, int margin, int imgW, int imgH, FollowPath& out);

}  // namespace ltxag
