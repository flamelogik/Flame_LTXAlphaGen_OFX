// run_plan.h: the planning code shared by the plugin and ltxag-run.
//  1. manifestJson and CropStager give exactly what plugin.cpp's process() wrote before they were factored
//     out (the old code is kept here as the reference).
//  2. The CLI's --estimate plans what the shared code (= the plugin's process()) plans for the same inputs:
//     the same GPU / RAM numbers are fed to both ($LTXAG_TEST_VRAM_GB / $LTXAG_TEST_RAM_GB in the CLI).
// Usage: test_run_plan <path to ltxag-run>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "half.h"
#include "run_plan.h"

using namespace ltxag;

static int failures = 0;
#define CHECK(c)                                                    \
  do {                                                              \
    if (!(c)) {                                                     \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++failures;                                                   \
    }                                                               \
  } while (0)

// The manifest code of plugin.cpp process() before run_plan (0954476), for a fixed set of values.
static std::string oldManifest(const ManifestSpec& s) {
  std::ostringstream js;
  js << "{\"job_id\":" << jsonStr(s.jobId) << ",\"node_id\":" << jsonStr(s.nodeId)
     << ",\"input\":" << jsonStr(s.input) << ",\"width\":" << s.width << ",\"height\":" << s.height
     << ",\"full_width\":" << s.fullWidth << ",\"full_height\":" << s.fullHeight;
  if (s.useRoi) js << ",\"roi\":[" << s.roi.x << "," << s.roi.y << "," << s.roi.w << "," << s.roi.h << "]";
  js << ",\"merge\":" << (s.flowMerge ? "\"flow\"" : "\"smooth\"") << ",\"frames\":" << s.frames << ",\"chunks\":[";
  for (size_t c = 0; c < s.chunks.size(); ++c)
    js << (c ? "," : "") << "[" << s.chunks[c].start << "," << s.chunks[c].len << "]";
  js << "],\"holds\":[";
  for (size_t c = 0; c < s.chunks.size(); ++c) js << (c ? "," : "") << s.chunks[c].hold;
  js << "],\"frame_keys\":[";
  for (int f = 0; f < s.frames; ++f) js << (f ? "," : "") << jsonStr(s.keys[f]);
  js << "],\"contrib\":[";
  for (int f = 0; f < s.frames; ++f) {
    js << (f ? "," : "") << "[";
    const auto contrib = frameContributions(s.chunks, f, s.overlap, !s.flowMerge);
    for (size_t c = 0; c < contrib.size(); ++c)
      js << (c ? "," : "") << "[" << contrib[c].chunk << "," << contrib[c].weight << "]";
    js << "]";
  }
  js << "],\"cache_root\":" << jsonStr(s.cacheRoot) << ",\"worker\":" << jsonStr(s.worker);
  js << ",\"colour\":" << jsonStr(s.colour) << ",\"colour_tag\":" << jsonStr(s.colourTag);
  if (s.real) {
    js << ",\"worker_python\":" << jsonStr(s.workerPython) << ",\"worker_args\":[\"--model-dir\","
       << jsonStr(s.modelDir) << ",\"--embeddings\"," << jsonStr(s.embeddings)
       << "],\"worker_socket\":" << jsonStr(s.workerSocket) << ",\"model_dir\":" << jsonStr(s.modelDir)
       << ",\"ocio_config\":\"\",\"seed\":1234";
  }
  js << ",\"unload\":" << (s.unload ? "true" : "false");
  js << ",\"seconds\":" << s.seconds << ",\"simulate\":" << jsonStr(s.simulate)
     << ",\"precision\":" << jsonStr(s.precision) << ",\"memory\":" << jsonStr(s.memory)
     << ",\"offload\":" << jsonStr(s.offload) << ",\"sim_vram_gb\":" << s.simVramGB << ",\"sim_ram_gb\":" << s.simRamGB
     << ",\"vram\":" << s.vramJson << ",\"flame_pid\":" << s.flamePid << ",\"title\":" << jsonStr(s.title) << "}";
  return js.str();
}

static void testManifest() {
  for (int real = 0; real < 2; ++real)
    for (int flow = 0; flow < 2; ++flow) {
      ManifestSpec s;
      s.jobId = "123-0-456", s.nodeId = "ab\"12", s.input = "/dev/shm/x_in.bin";
      s.width = 512, s.height = 384, s.fullWidth = 1920, s.fullHeight = 1080, s.frames = 200;
      s.useRoi = real, s.roi = {10, 20, 512, 384};
      s.flowMerge = flow;
      s.chunks = planChunks(200, 145, 24), s.overlap = 24;
      for (int f = 0; f < 200; ++f) s.keys.push_back("k" + std::to_string(f));
      s.cacheRoot = "/c", s.worker = "/w/ltx_worker.py", s.colour = "Auto", s.colourTag = "ACEScg";
      s.real = real, s.workerPython = "/py", s.modelDir = "/m", s.embeddings = "/c/prompt-empty.safetensors";
      s.workerSocket = "/s.sock", s.seed = 1234, s.unload = flow, s.seconds = 10.0, s.precision = "fp8";
      s.memory = "fast", s.offload = "off", s.simVramGB = 0.0, s.simRamGB = 12.5, s.vramJson = "{\"x\":1}";
      s.flamePid = 4242, s.title = "LTX Alpha Gen - 200 frames";
      CHECK(manifestJson(s) == oldManifest(s));
      // Decisions 84/85: reverse and first_frame are appended only when set (the defaults keep the old bytes).
      s.reverse = true;
      std::string want = oldManifest(s);
      want.insert(want.size() - 1, ",\"reverse\":true");
      CHECK(manifestJson(s) == want);
      s.firstFrame = 37;
      want.insert(want.size() - 1, ",\"first_frame\":37");
      CHECK(manifestJson(s) == want);
      // Decision 87: roi_path, frame_numbers and empty_retry only in Follow mode (Fixed keeps the old bytes,
      // checked above with all three unset).
      s.roiPath = {{10, 20}, {12, 21}};
      s.frameNumbers = {37, 39};
      s.emptyRetryOverlap = 12;
      want.insert(want.size() - 1, ",\"roi_path\":[[10,20],[12,21]],\"frame_numbers\":[37,39],"
                                   "\"empty_retry\":{\"overlap\":12}");
      CHECK(manifestJson(s) == want);
    }
  // Staged position s holds frame stagedOffset(s): a permutation, reversed only with reverse.
  for (int s = 0; s < 7; ++s) {
    CHECK(stagedOffset(s, 7, false) == s);
    CHECK(stagedOffset(s, 7, true) == 6 - s);
    CHECK(stagedOffset(stagedOffset(s, 7, true), 7, true) == s);
  }
}

// Decision 87: staged frames without the empty ones, segments, and chunks planned per segment.
static void testFollowPlan() {
  std::vector<char> empty(12, 0);
  CHECK(stagedFrames(12, false, nullptr).size() == 12 && stagedFrames(12, true, nullptr)[0] == 11);
  for (int s = 0; s < 12; ++s) CHECK(stagedFrames(12, true, &empty)[size_t(s)] == stagedOffset(s, 12, true));
  empty[0] = empty[5] = empty[6] = 1;
  const std::vector<int> fw = stagedFrames(12, false, &empty), rv = stagedFrames(12, true, &empty);
  CHECK((fw == std::vector<int>{1, 2, 3, 4, 7, 8, 9, 10, 11}));
  CHECK((rv == std::vector<int>{11, 10, 9, 8, 7, 4, 3, 2, 1}));
  CHECK((segmentLengths(fw) == std::vector<int>{4, 5}) && (segmentLengths(rv) == std::vector<int>{5, 4}));
  CHECK(segmentLengths({}).empty() && (segmentLengths({3}) == std::vector<int>{1}));
  // One segment: exactly the plan without segments (fixed hold and Auto hold).
  for (int n : {20, 33, 100, 300})
    for (int size = 0; size < kChunkSizes; ++size)
      for (int hold : {1, 2, 4}) {
        auto want = planChunks(n, heldChunkLen(size, hold), heldOverlap(size, hold));
        for (auto& c : want) c.hold = hold;
        const auto got = planSegments({n}, size, hold, heldOverlap(size, hold), std::vector<double>(size_t(n), 0.0));
        CHECK(got.size() == want.size());
        for (size_t i = 0; i < got.size() && i < want.size(); ++i)
          CHECK(got[i].start == want[i].start && got[i].len == want[i].len && got[i].hold == want[i].hold);
      }
  std::vector<double> motion(120, 2.0);
  for (int f = 50; f < 70; ++f) motion[size_t(f)] = 60.0;
  const auto autoWant = planAutoChunks(autoHolds(motion), 2);
  const auto autoGot = planSegments({120}, 2, 0, kSizeOverlap[2], motion);
  CHECK(autoGot.size() == autoWant.size());
  for (size_t i = 0; i < autoGot.size() && i < autoWant.size(); ++i)
    CHECK(autoGot[i].start == autoWant[i].start && autoGot[i].len == autoWant[i].len &&
          autoGot[i].hold == autoWant[i].hold);
  // Two segments (40 + 50 staged frames, Quarter): no chunk crosses the gap, every frame is covered, and the
  // weights stay within a segment (frameContributions: no crossfade between chunks that do not overlap).
  const auto seg = planSegments({40, 50}, 2, 1, kSizeOverlap[2], std::vector<double>(90, 0.0));
  for (const auto& c : seg) CHECK(c.end() < 40 || c.start >= 40);
  for (int f = 0; f < 90; ++f) {
    const auto contrib = frameContributions(seg, f, kSizeOverlap[2], true);
    float sum = 0.0f;
    for (const auto& c : contrib) {
      sum += c.weight;
      CHECK(f >= seg[size_t(c.chunk)].start && f <= seg[size_t(c.chunk)].end());
      CHECK((f < 40) == (seg[size_t(c.chunk)].start < 40));
    }
    CHECK(std::fabs(sum - 1.0f) < 1e-5f);
  }
  // A big jump at a segment's first frame (the gap) raises no hold: Auto plans the segment as if alone.
  std::vector<double> jump(60, 1.0);
  jump[30] = 200.0;
  const auto aj = planSegments({30, 30}, 2, 0, kSizeOverlap[2], jump);
  for (const auto& c : aj) CHECK(c.hold == 1);
  CHECK(followChunkMode(0) == kChunkModeQuarter && kSizeLen[followChunkMode(0) - 1] == 33 && followChunkMode(1) == 1);
  // followHash: changes with the path, stable for the same path.
  FollowPath p;
  p.w = 512, p.h = 512, p.x = {0, 10, -1}, p.y = {5, 5, -1}, p.empty = {0, 0, 1};
  const int h1 = followHash(p);
  CHECK(h1 == followHash(p) && h1 >= 0);
  p.x[1] = 11;
  CHECK(followHash(p) != h1);
}

// The staging row loop of plugin.cpp process() before run_plan, for one row.
static void oldRow(const RoiBox& box, int w, bool useRoi, bool mask, MotionAnalyzer* analyzer, int row,
                   const float* fullRow, int sc, uint16_t* out) {
  const int cw = box.w;
  std::vector<float> rgb(size_t(cw) * 3), maskRow(static_cast<size_t>(w));
  const float* p = fullRow + size_t(box.x) * sc;
  const bool blackOut = useRoi && mask;
  for (int x = 0; x < cw; ++x)
    for (int k = 0; k < 3; ++k) rgb[size_t(x) * 3 + k] = p[size_t(x) * sc + k];
  if (useRoi && (blackOut || analyzer)) roiRowAlpha(fullRow, sc, w, maskRow.data());
  if (analyzer) analyzer->addRow(row, rgb.data(), useRoi ? maskRow.data() + box.x : nullptr);
  if (blackOut)
    for (int x = 0; x < cw; ++x)
      for (int k = 0; k < 3; ++k) rgb[size_t(x) * 3 + k] *= maskRow[size_t(box.x + x)];
  floatToHalf(rgb.data(), out, rgb.size());
}

static void testStagerOrigin() {  // decision 87: setOrigin = a stager made with the moved box
  const int W = 96, H = 40, C = 4;
  std::vector<float> img(size_t(W) * H * C);
  for (size_t i = 0; i < img.size(); ++i) img[i] = float((i * 40503u) % 777) / 776.0f;
  CropStager moving(RoiBox{0, 0, 32, 16}, W, true, true, nullptr);
  for (int ox : {0, 7, 64}) {
    const RoiBox b{ox, 3 + ox / 8, 32, 16};
    moving.setOrigin(b.x, b.y);
    CropStager fixedSt(b, W, true, true, nullptr);
    for (int y = 0; y < b.h; ++y) {
      std::vector<uint16_t> o1(size_t(b.w) * 3), o2(size_t(b.w) * 3);
      const float* row = img.data() + size_t(b.y + y) * W * C;
      moving.row(y, row, C, o1.data());
      fixedSt.row(y, row, C, o2.data());
      CHECK(o1 == o2);
    }
  }
}

static void testStager() {
  testStagerOrigin();
  const int W = 96, H = 40, C = 4;
  std::vector<float> img(size_t(W) * H * C);
  for (size_t i = 0; i < img.size(); ++i) img[i] = float((i * 2654435761u) % 1000) / 999.0f;
  const RoiBox box{16, 4, 64, 32};
  for (int useRoi = 0; useRoi < 2; ++useRoi)
    for (int mask = 0; mask < 2; ++mask) {
      MotionAnalyzer a1(box.w, box.h), a2(box.w, box.h);
      CropStager st(box, W, useRoi, mask, &a1);
      for (int frame = 0; frame < 2; ++frame) {
        for (int y = 0; y < box.h; ++y) {
          std::vector<uint16_t> o1(size_t(box.w) * 3), o2(size_t(box.w) * 3);
          const float* row = img.data() + size_t(box.y + y) * W * C + frame;  // shifted by a value per frame
          st.row(y, row, C, o1.data());
          oldRow(box, W, useRoi, mask, &a2, y, row, C, o2.data());
          CHECK(o1 == o2);
        }
        CHECK(a1.endFrame() == a2.endFrame());
      }
    }
}

// A probe with fixed numbers, as the CLI sees them with $LTXAG_TEST_VRAM_GB / $LTXAG_TEST_RAM_GB.
static MemoryProbe fakeProbe(double vf, double vt, double ra, double rt) {
  MemoryProbe p;
  p.vram = [=] {
    VramInfo v;
    v.ok = true, v.freeGB = vf, v.totalGB = vt, v.name = "test GPU", v.driver = "test";
    return v;
  };
  p.ram = [=] {
    HostRam r;
    r.ok = true, r.availableGB = ra, r.totalGB = rt;
    return r;
  };
  p.residentGB = [](unsigned& pid) { return pid = 0, 0.0; };
  p.residentRamGB = [] { return 0.0; };
  return p;
}

static std::string field(const std::string& j, const std::string& key) {  // "key":value, compact JSON
  const std::string k = "\"" + key + "\":";
  const auto p = j.find(k);
  if (p == std::string::npos) return "?";
  size_t b = p + k.size();
  if (j[b] == '"') return j.substr(b + 1, j.find('"', b + 1) - b - 1);
  return j.substr(b, j.find_first_of(",}", b) - b);
}

struct Case {
  double vf, vt, ra, rt;
  int w, h, n;
  const char *memory, *chunk, *hold, *precision;
};

static void testCliPlan(const char* cli) {
  const Case cases[] = {
      {90, 96, 200, 256, 1920, 1080, 200, "auto", "auto", "1", "bf16"},
      {90, 96, 200, 256, 1920, 1080, 200, "auto", "auto", "auto", "fp8"},
      {30, 32, 100, 128, 1920, 1080, 145, "auto", "auto", "1", "fp8"},
      {30, 32, 100, 128, 3840, 2160, 97, "auto", "auto", "2", "fp8"},
      {14, 16, 60, 64, 1920, 1080, 145, "auto", "auto", "1", "fp8"},
      {10, 12, 30, 32, 1920, 1080, 145, "auto", "auto", "1", "fp8"},
      {20, 24, 100, 128, 1280, 720, 300, "fast", "half", "4", "fp8"},
      {20, 24, 100, 128, 1280, 720, 300, "balanced", "auto", "1", ""},
      {20, 24, 30, 32, 1920, 1080, 145, "low", "quarter", "auto", ""},
  };
  for (const Case& c : cases) {
    const MemoryProbe p = fakeProbe(c.vf, c.vt, c.ra, c.rt);
    // What plugin.cpp process() does, step by step, with Unload GPU on (the CLI always unloads).
    const RunDefaults d = runDefaults(p.vram(), UserConfig(), false);
    const MemoryTier req = memoryTierFromKey(c.memory);
    int prec = std::string(c.precision).empty() ? d.precision : std::string(c.precision) == "fp8";
    if (req == MemoryTier::Balanced || req == MemoryTier::Low) prec = 1;
    const int chunkMode = std::string(c.chunk) == "full" ? 1 : std::string(c.chunk) == "half" ? 2
                        : std::string(c.chunk) == "quarter" ? 3 : 0;
    const int hold = std::string(c.hold) == "auto" ? 0 : std::atoi(c.hold);
    bool unload = true;
    MemoryTier tier = req;
    const bool diskOK = diskOffloadAllowed(UserConfig(), LTXAG_DEV_BUILD);
    if (req == MemoryTier::Auto) {
      tier = pickAutoTier(p, chunkMode, prec == 1, c.w, c.h, c.n, unload, d.headroomGB, hold ? hold : kAutoMaxHold,
                          diskOK);
      if ((tier == MemoryTier::Balanced || tier == MemoryTier::Low) && prec == 0) tier = MemoryTier::Fast;
    }
    const Offload off = offloadFor(p, tier, c.n, c.w, c.h, diskOK);
    const RunPlan rp = planRun(p, chunkMode, prec == 1, tier, off, c.w, c.h, c.n, unload, d.headroomGB, hold);
    const PreflightCheck pc = checkPreflight(p, prec ? "fp8" : "bf16", prec == 1, rp.modelFrames, c.w, c.h, c.n, tier,
                                             req == MemoryTier::Auto, off, diskOK, false, d.headroomGB, 0, 0, 0, unload);
    char cmd[1024];
    std::snprintf(cmd, sizeof cmd,
                  "env -u LTXAG_SIM_VRAM_GB -u LTXAG_SIM_RAM_GB -u LTXAG_OFFLOAD_DISK LTXAG_TEST_VRAM_GB=%g,%g "
                  "LTXAG_TEST_RAM_GB=%g,%g '%s' --estimate --width %d --height %d --frames %d --memory %s --chunk %s "
                  "--hold %s %s%s",
                  c.vf, c.vt, c.ra, c.rt, cli, c.w, c.h, c.n, c.memory, c.chunk, c.hold,
                  *c.precision ? "--precision " : "", c.precision);
    FILE* f = popen(cmd, "r");
    std::string outText;
    char buf[4096];
    while (f && std::fgets(buf, sizeof buf, f)) outText += buf;
    const int rc = f ? pclose(f) : -1;
    CHECK(rc == 0);
    char need[32], avail[32];
    std::snprintf(need, sizeof need, "%.2f", pc.need);
    std::snprintf(avail, sizeof avail, "%.2f", pc.available);
    const bool ok = field(outText, "memory") == kMemoryTierKeys[int(tier)] &&
                    field(outText, "offload") == offloadArg(off) &&
                    field(outText, "chunk_size") == std::to_string(kSizeLen[rp.sizeIdx]) &&
                    field(outText, "overlap") == std::to_string(rp.overlap) &&
                    field(outText, "model_frames") == std::to_string(rp.modelFrames) &&
                    field(outText, "need_gb") == need && field(outText, "available_gb") == avail &&
                    field(outText, "fits") == (pc.fits() ? "true" : "false");
    if (!ok) std::fprintf(stderr, "case %dx%dx%d %s: plugin plan %s/%s/%d/%s need %s; cli %s\n", c.w, c.h, c.n,
                          c.memory, kMemoryTierKeys[int(tier)], offloadArg(off), kSizeLen[rp.sizeIdx], need, avail,
                          outText.c_str());
    CHECK(ok);
    if (hold != 0) {  // the fixed-hold chunk list too
      std::string cs = "[";
      for (size_t i = 0; i < rp.chunks.size(); ++i)
        cs += std::string(i ? "," : "") + "[" + std::to_string(rp.chunks[i].start) + "," +
              std::to_string(rp.chunks[i].len) + "," + std::to_string(rp.chunks[i].hold) + "]";
      cs += "]";
      CHECK(outText.find("\"chunks\":" + cs) != std::string::npos);
    }
  }
}

// Decision 85: Range In / Out, counted from 1; 0 = the clip's first / last frame; clamped; empty = an error.
static void testRange() {
  FrameRange r;
  std::string err;
  CHECK(resolveRange(0, 0, 50, r, err) && r.first == 0 && r.n == 50 && !r.set);
  CHECK(resolveRange(1, 50, 50, r, err) && r.first == 0 && r.n == 50 && !r.set);
  CHECK(resolveRange(11, 40, 50, r, err) && r.first == 10 && r.n == 30 && r.set);
  CHECK(resolveRange(31, 0, 50, r, err) && r.first == 30 && r.n == 20 && r.set);
  CHECK(resolveRange(0, 10, 50, r, err) && r.first == 0 && r.n == 10 && r.set);
  CHECK(resolveRange(40, 99, 50, r, err) && r.first == 39 && r.n == 11 && r.set);  // Out clamped
  CHECK(resolveRange(7, 7, 50, r, err) && r.first == 6 && r.n == 1);
  err.clear();
  CHECK(!resolveRange(45, 40, 50, r, err) && err.find("after Range Out") != std::string::npos);
  err.clear();
  CHECK(!resolveRange(60, 0, 50, r, err) && err.find("last frame (50)") != std::string::npos);
}

// Decision 86: job.py's status as json.dump writes it.
static void testStatusLists() {
  const std::string st = "{\"state\": \"done\", \"frames\": 50, \"empty_chunks\": [[2, 18, 50], [4, 90, 99]], "
                         "\"warning\": \"Chunks 2 (frames 18-50), 4 (frames 90-99) came back empty\"}";
  CHECK(jsonList(st, "empty_chunks") == "[[2, 18, 50], [4, 90, 99]]");
  CHECK(emptyChunkCount(st) == 2);
  CHECK(jsonField(st, "warning") == "Chunks 2 (frames 18-50), 4 (frames 90-99) came back empty");
  CHECK(jsonList("{\"state\": \"done\"}", "empty_chunks").empty() && emptyChunkCount("{}") == 0);
  CHECK(emptyChunkCount("{\"empty_chunks\": [[1, 1, 73]]}") == 1);
}

int main(int argc, char** argv) {
  testManifest();
  testRange();
  testStatusLists();
  testStager();
  testFollowPlan();
  if (argc > 1) testCliPlan(argv[1]);
  if (failures) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("run_plan: all checks passed\n");
  return 0;
}
