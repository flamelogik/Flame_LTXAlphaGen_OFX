// Plain-assert tests for roi; run via ctest.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "roi.h"

using namespace ltxag;

static int failures = 0;
#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                        \
      std::fprintf(stderr, "\n");                               \
      ++failures;                                               \
    }                                                           \
  } while (0)

static bool contains(const RoiBox& r, const RoiBounds& b, int margin, int W, int H) {
  const int mx = std::max(margin, kRoiMinMargin);
  return r.x <= std::max(0, b.x0 - mx) && r.y <= std::max(0, b.y0 - mx) &&
         r.x + r.w >= std::min(W, b.x1 + 1 + mx) && r.y + r.h >= std::min(H, b.y1 + 1 + mx);
}

int main() {
  // Sweep boxes and margins on HD and an odd-sized image.
  for (int W : {1920, 1000, 300}) {
    for (int H : {1080, 540, 200}) {
      for (int margin : {0, 32, 64, 300}) {
        for (int bx : {0, 5, W / 2, W - 3}) {
          for (int by : {0, 7, H / 2, H - 2}) {
            RoiBounds b;
            b.include(bx, by);
            b.include(std::min(W - 1, bx + 40), std::min(H - 1, by + 20));
            const RoiBox r = expandRoi(b, margin, W, H);
            CHECK(r.x >= 0 && r.y >= 0 && r.x + r.w <= W && r.y + r.h <= H,
                  "outside image %dx%d box %d,%d %dx%d", W, H, r.x, r.y, r.w, r.h);
            CHECK(r.w % 32 == 0 || r.w == W, "w=%d not /32 (W=%d)", r.w, W);
            CHECK(r.h % 32 == 0 || r.h == H, "h=%d not /32 (H=%d)", r.h, H);
            CHECK(r.w >= std::min(kRoiMinSide, W) && r.h >= std::min(kRoiMinSide, H),
                  "below minimum %dx%d", r.w, r.h);
            CHECK(contains(r, b, margin, W, H), "box %d,%d %dx%d misses bounds", r.x, r.y, r.w, r.h);
          }
        }
      }
    }
  }
  {  // a big object keeps its margin: 1000 wide + 2*64 -> 1128 -> 1152
    RoiBounds b;
    b.include(400, 300);
    b.include(1399, 800);
    const RoiBox r = expandRoi(b, 64, 1920, 1080);
    CHECK(r.w == 1152 && r.x == 400 - 64 - 12, "wide box x=%d w=%d", r.x, r.w);
    CHECK(r.h == 640 + 0 || r.h == 640, "tall box h=%d", r.h);  // 501+128=629 -> 640
  }
  {  // alpha scan: opaque is not a matte; a matte gives bounds
    RoiScan opaque;
    const float o[8] = {0, 0, 0, 1, 1, 1, 1, 1};
    opaque.addRow(o, 4, 2, 0);
    CHECK(!opaque.alphaVaries, "opaque alpha is not a matte");
    RoiScan m;
    const float row[12] = {0, 0, 0, 0, 0.2f, 0.2f, 0.2f, 0.5f, 1, 1, 1, 1};  // alpha 0, 0.5, 1
    m.addRow(row, 4, 3, 7);
    CHECK(m.alphaVaries && m.alpha.x0 == 1 && m.alpha.x1 == 2 && m.alpha.y0 == 7, "matte bounds");
    RoiScan rgb;
    const float c3[6] = {0, 0, 0, 1, 1, 1};
    rgb.addRow(c3, 3, 2, 0);
    CHECK(!rgb.alphaVaries && !rgb.alpha.any(), "RGB has no matte");
    float v[3];
    roiRowAlpha(row, 4, 3, v);
    CHECK(v[0] == 0.0f && v[1] == 0.5f && v[2] == 1.0f, "alpha values");
    roiRowAlpha(c3, 3, 2, v);
    CHECK(v[0] == 1.0f && v[1] == 1.0f, "RGB alpha is 1");
  }
  // Decision 87, Follow subject.
  {
    auto box = [](int x0, int y0, int x1, int y1) {
      RoiBounds b;
      b.include(x0, y0);
      b.include(x1, y1);
      return b;
    };
    // Size: the largest per-frame box + 2 x margin, >= 512, x32; a 100x60 subject panning across HD.
    std::vector<RoiBounds> pan;
    for (int f = 0; f < 40; ++f) pan.push_back(box(100 + 40 * f, 500, 199 + 40 * f, 559));
    pan[7] = box(380, 490, 519, 569);  // one larger frame (140x80) decides the size
    FollowPath p;
    CHECK(followPath(pan, 64, 1920, 1080, p), "follow path");
    CHECK(p.w == 512 && p.h == 512, "size %dx%d (min side 512)", p.w, p.h);
    std::vector<RoiBounds> big = pan;
    big[3] = box(100, 100, 699, 300);  // 600x201 + 2x64 -> 728 -> 736; 201 + 128 = 329 -> 512
    CHECK(followPath(big, 64, 1920, 1080, p) && p.w == 736 && p.h == 512, "size from the largest box %dx%d", p.w, p.h);
    CHECK(followPath(big, 64, 700, 1080, p) && p.w == 700, "size clamped to the image %d", p.w);
    // Every frame: inside the image, the frame's own box inside the crop, and smooth: a steady pan moves the
    // crop by the pan speed (40 px) once the window is full.
    CHECK(followPath(pan, 64, 1920, 1080, p), "follow path");
    for (int f = 0; f < 40; ++f) {
      CHECK(p.x[f] >= 0 && p.x[f] + p.w <= 1920 && p.y[f] >= 0 && p.y[f] + p.h <= 1080, "inside the image f=%d", f);
      const bool atEdge = p.x[f] == 1920 - p.w;
      CHECK(atEdge || (p.x[f] <= pan[f].x0 && p.x[f] + p.w > pan[f].x1), "box inside the crop f=%d", f);
    }
    CHECK(p.x[20] - p.x[19] == 40, "steady pan: crop moves 40 px/frame (%d)", p.x[20] - p.x[19]);
    // Smoothing: a one-frame jump of the box centre by 90 px moves the crop by about 90/9 = 10 px only
    // (the box itself still fits inside).
    std::vector<RoiBounds> still(30, box(900, 500, 999, 559));
    still[15] = box(990, 500, 1089, 559);
    CHECK(followPath(still, 64, 1920, 1080, p), "follow path");
    CHECK(p.x[14] - p.x[0] == 10 && p.x[16] - p.x[0] == 10, "jump smoothed over 9 frames (%d, %d)",
          p.x[14] - p.x[0], p.x[16] - p.x[0]);
    CHECK(p.x[0] == p.x[29] && p.x[5] == p.x[0], "still frames keep their crop");
    CHECK(p.x[15] <= 990 && p.x[15] + p.w > 1089, "the jumped box stays inside its crop");
    // Edges: the subject leaving the frame on the right: the crop stops at the edge, the box drifts out of
    // its centre to the side (no padding beyond the image).
    std::vector<RoiBounds> exitR;
    for (int f = 0; f < 20; ++f) exitR.push_back(box(1500 + 20 * f, 500, std::min(1919, 1599 + 20 * f), 559));
    CHECK(followPath(exitR, 64, 1920, 1080, p), "follow path");
    CHECK(p.x[19] == 1920 - p.w && p.x[12] == 1920 - p.w, "crop stops at the edge (%d)", p.x[19]);
    const double c0 = 1550 - p.x[0] - p.w / 2.0, c19 = 1500 + 20 * 19 + (1919 - 1500 - 380) / 2.0 - p.x[19] - p.w / 2.0;
    CHECK(c19 > c0 + 100, "subject drifts to the side at the edge (%.0f -> %.0f)", c0, c19);
    // Empty frames: no crop, and a gap splits the smoothing (no averaging across it).
    std::vector<RoiBounds> gap(30, box(200, 500, 299, 559));
    for (int f = 10; f < 14; ++f) gap[f] = RoiBounds();
    for (int f = 14; f < 30; ++f) gap[f] = box(1400, 500, 1499, 559);
    CHECK(followPath(gap, 64, 1920, 1080, p), "follow path");
    CHECK(p.emptyCount() == 4 && p.empty[10] && !p.empty[9] && !p.empty[14], "empty frames marked");
    CHECK(p.x[10] == -1 && p.y[13] == -1, "no crop on empty frames");
    CHECK(p.x[9] == p.x[0] && p.x[14] == p.x[29], "segments smoothed separately (%d %d / %d %d)", p.x[0], p.x[9],
          p.x[14], p.x[29]);
    // All empty: false (the error of an empty ROI).
    CHECK(!followPath(std::vector<RoiBounds>(5), 64, 1920, 1080, p), "all empty");
    // RoiScan records per-frame bounds after beginFrame() and keeps the union.
    RoiScan scan;
    const float rowA[8] = {0, 0, 0, 1, 0, 0, 0, 0};
    const float rowB[8] = {0, 0, 0, 0, 0, 0, 0, 1};
    scan.beginFrame();
    scan.addRow(rowA, 4, 2, 3);
    scan.beginFrame();
    scan.addRow(rowB, 4, 2, 5);
    scan.beginFrame();
    CHECK(scan.frames.size() == 3 && scan.frames[0].x0 == 0 && scan.frames[1].x0 == 1 && !scan.frames[2].any(),
          "per-frame bounds");
    CHECK(scan.alpha.x0 == 0 && scan.alpha.x1 == 1 && scan.alpha.y0 == 3 && scan.alpha.y1 == 5, "union kept");
  }
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_roi: all checks passed\n");
  return 0;
}
