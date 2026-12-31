#include "roi.h"

#include <algorithm>
#include <cmath>

namespace ltxag {

void RoiBounds::include(int x, int y) {
  x0 = std::min(x0, x);
  y0 = std::min(y0, y);
  x1 = std::max(x1, x);
  y1 = std::max(y1, y);
}

void RoiScan::addRow(const float* px, int comps, int w, int y) {
  if (comps != 4) return;  // no alpha: opaque, not a matte
  for (int x = 0; x < w; ++x) {
    const float a = px[size_t(x) * 4 + 3];
    if (a < 0.99f) alphaVaries = true;
    if (a > kRoiThreshold) {
      alpha.include(x, y);
      if (!frames.empty()) frames.back().include(x, y);
    }
  }
}

void roiRowAlpha(const float* px, int comps, int w, float* out) {
  for (int x = 0; x < w; ++x)
    out[x] = comps == 4 ? std::min(1.0f, std::max(0.0f, px[size_t(x) * 4 + 3])) : 1.0f;
}

// [lo, hi] inclusive -> start and length along one axis of size `size`.
static void fitAxis(int lo, int hi, int margin, int size, int& start, int& len) {
  int a = std::max(0, lo - margin), b = std::min(size, hi + 1 + margin);  // [a, b)
  int want = std::max(b - a, std::min(kRoiMinSide, size));
  want = (want + kRoiMultiple - 1) / kRoiMultiple * kRoiMultiple;
  want = std::min(want, size);
  start = (a + b) / 2 - want / 2;  // centred on the grown box, then slid into the image
  start = std::max(0, std::min(start, size - want));
  len = want;
}

RoiBox expandRoi(const RoiBounds& b, int margin, int imgW, int imgH) {
  RoiBox r{};
  fitAxis(b.x0, b.x1, std::max(margin, kRoiMinMargin), imgW, r.x, r.w);
  fitAxis(b.y0, b.y1, std::max(margin, kRoiMinMargin), imgH, r.y, r.h);
  return r;
}

int FollowPath::emptyCount() const { return int(std::count(empty.begin(), empty.end(), char(1))); }

// One axis of the follow crop: the size (like fitAxis, from the largest box) and per frame the origin.
static int followSize(int largest, int margin, int size) {
  int want = std::max(largest + 2 * margin, std::min(kRoiMinSide, size));
  want = (want + kRoiMultiple - 1) / kRoiMultiple * kRoiMultiple;
  return std::min(want, size);
}

static void followAxis(const std::vector<int>& lo, const std::vector<int>& hi, const std::vector<char>& empty,
                       int margin, int want, int size, std::vector<int>& start) {
  const int n = int(lo.size());
  start.assign(size_t(n), -1);
  for (int a = 0; a < n;) {  // runs of non-empty frames, smoothed separately
    if (empty[size_t(a)]) {
      ++a;
      continue;
    }
    int b = a;
    while (b + 1 < n && !empty[size_t(b + 1)]) ++b;
    for (int f = a; f <= b; ++f) {
      const int r = std::min(kFollowSmooth / 2, std::min(f - a, b - f));  // symmetric: no lag at the ends
      double c = 0.0;
      for (int g = f - r; g <= f + r; ++g) c += 0.5 * (lo[size_t(g)] + hi[size_t(g)] + 1);
      c /= 2 * r + 1;
      int s = int(std::lround(c - 0.5 * want));
      const int boxLen = hi[size_t(f)] - lo[size_t(f)] + 1;
      const int keep = std::max(0, std::min(margin, (want - boxLen) / 2));  // margin that fits around the box
      s = std::min(s, lo[size_t(f)] - keep);
      s = std::max(s, hi[size_t(f)] + 1 + keep - want);
      start[size_t(f)] = std::max(0, std::min(s, size - want));  // at the image edge: the subject drifts
    }
    a = b + 1;
  }
}

bool followPath(const std::vector<RoiBounds>& perFrame, int margin, int imgW, int imgH, FollowPath& out) {
  margin = std::max(margin, kRoiMinMargin);
  const size_t n = perFrame.size();
  out = FollowPath();
  out.empty.assign(n, 0);
  std::vector<int> x0(n, 0), x1(n, 0), y0(n, 0), y1(n, 0);
  int bw = 0, bh = 0;
  for (size_t f = 0; f < n; ++f) {
    const RoiBounds& b = perFrame[f];
    if (!b.any()) {
      out.empty[f] = 1;
      continue;
    }
    x0[f] = b.x0, x1[f] = b.x1, y0[f] = b.y0, y1[f] = b.y1;
    bw = std::max(bw, b.x1 - b.x0 + 1);
    bh = std::max(bh, b.y1 - b.y0 + 1);
  }
  if (out.emptyCount() == int(n)) return false;
  out.w = followSize(bw, margin, imgW);
  out.h = followSize(bh, margin, imgH);
  followAxis(x0, x1, out.empty, margin, out.w, imgW, out.x);
  followAxis(y0, y1, out.empty, margin, out.h, imgH, out.y);
  return true;
}

}  // namespace ltxag
