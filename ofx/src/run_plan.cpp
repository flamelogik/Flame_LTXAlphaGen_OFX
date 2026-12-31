#include "run_plan.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "cache.h"
#include "half.h"
#include "log.h"

namespace ltxag {

namespace {
// Decision 34(a): bf16 is the built-in default only if a full HD chunk fits (vram_estimate.h).
constexpr int kDefaultCheckW = 1920, kDefaultCheckH = 1080, kDefaultCheckFrames = 145;

std::string fmtGB(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.1f", v);
  return b;
}
}  // namespace

RunDefaults runDefaults(const VramInfo& v, const UserConfig& cfg, bool mps) {
  RunDefaults d;
  d.headroomGB = v.ok ? std::round(v.freeGB * 0.05 * 10.0) / 10.0 : 2.0;
  const double bf16Need =
      estimateVramNeed(false, kDefaultCheckW, kDefaultCheckH, kDefaultCheckFrames, false, mps).gb;
  d.precision = (!mps && v.ok && v.freeGB - d.headroomGB < bf16Need) ? 1 : 0;
  std::string src = v.ok ? "built-in (free " + fmtGB(v.freeGB) + " of " + fmtGB(v.totalGB) + " GB)"
                         : "built-in (GPU memory unavailable)";
  if (cfg.count("precision")) d.precision = cfg.at("precision") == "fp8" ? 1 : 0;
  if (cfg.count("headroom_gb")) d.headroomGB = std::atof(cfg.at("headroom_gb").c_str());
  if (cfg.count("unload")) d.unload = cfg.at("unload") == "1";
  if (cfg.count("memory")) d.memory = memoryTierFromKey(cfg.at("memory"));
  if (cfg.count("precision") || cfg.count("headroom_gb") || cfg.count("unload") || cfg.count("memory"))
    src += " + user config";
  d.source = src;
  return d;
}

std::string effectivePrecisionName(bool fp8, const UserConfig& cfg, bool mps) {
  if (mps && !fp8 && cfg.count("transformer_fp16") && cfg.at("transformer_fp16") == "1") return "fp16";
  return fp8 ? "fp8" : "bf16";
}

VramNeed chunkVramNeed(bool fp8, MemoryTier tier, Offload offload, int w, int h, int modelFrames, bool resident,
                       bool mps) {
  return offload != Offload::Off ? estimateVramNeedOffload(w, h, modelFrames, tier == MemoryTier::Low)
                                 : estimateVramNeed(fp8, w, h, modelFrames, resident, mps);
}

// Decision 61: Auto takes the longest chunk size whose estimated need fits the available
// memory, else the smallest. Without NVML it takes Full. The overlap goes with the size.
// With a Frame Hold (74) the model frames of a chunk are what counts. With offload (82) every
// chunk streams all weights on every step, so the cost is per chunk: the longest that fits is
// also the fastest (the same rule, on the offload estimate). Unload GPU off (`unload` false) that
// does not fit but would with it on: on for this run (chooseChunk, ofx/MEMORY.md "Per-run overrides").
ChunkChoice chooseChunkSize(const MemoryProbe& p, int mode, bool fp8, MemoryTier tier, Offload offload, int w, int h,
                            int frames, bool unload, double head, int hold) {
  const VramInfo v = p.vram();
  unsigned pid = 0;
  const double available = availableGPU(v, p.residentGB(pid), head);
  double needRes[kChunkSizes], needUnl[kChunkSizes];
  for (int s = 0; s < kChunkSizes; ++s) {
    const int mf = heldModelFrames(std::min(heldChunkLen(s, hold), frames), hold);
    needRes[s] = chunkVramNeed(fp8, tier, offload, w, h, mf, true, p.mps).gb;
    needUnl[s] = chunkVramNeed(fp8, tier, offload, w, h, mf, false, p.mps).gb;
    if (mode == 0 && v.ok)
      LOGI("chunk size auto: %d frames/chunk needs %.1f GB (%.1f with the transformer resident; %s, offload %s), "
           "available %.1f GB", kSizeLen[s], needUnl[s], needRes[s], kMemoryTierKeys[int(tier)], offloadArg(offload),
           available);
  }
  return chooseChunk(mode, needRes, needUnl, available, v.ok, unload);
}

bool hostRamFits(const MemoryProbe& p, MemoryTier t, Offload o, int clipFrames, int w, int h) {
  const HostRam hr = p.ram();
  return !hr.ok || estimateHostRam(t, o, clipFrames, w, h, hr.totalGB).gb <= hr.availableGB + p.residentRamGB();
}

Offload offloadFor(const MemoryProbe& p, MemoryTier t, int clipFrames, int w, int h, bool diskOK) {
  return offloadForTier(t, t != MemoryTier::Low || hostRamFits(p, t, Offload::Ram, clipFrames, w, h), diskOK);
}

// Decision 82, Memory Auto: the first of Fast, Balanced, Low Memory whose GPU estimate (at the chunk
// size Chunk Size would take) and host RAM need both fit. Fast is tried with Unload on before a higher
// tier (`unload` in/out: on for this run if Fast fits only that way). Nothing fits on the GPU: Low
// Memory, the least demanding, and the preflight asks (GPU or host memory). Disk is asked about too.
MemoryTier pickAutoTier(const MemoryProbe& p, int chunkMode, bool fp8, int w, int h, int clipFrames, bool& unload,
                        double head, int hold, bool diskOK) {
  for (MemoryTier t : {MemoryTier::Fast, MemoryTier::Balanced, MemoryTier::Low}) {
    const Offload o = offloadFor(p, t, clipFrames, w, h, diskOK);
    const ChunkChoice c = chooseChunkSize(p, chunkMode, t == MemoryTier::Fast ? fp8 : true, t, o, w, h, clipFrames,
                                          unload, head, hold);
    const bool ram = o == Offload::Off || hostRamFits(p, t, o, clipFrames, w, h);
    LOGI("memory auto: %s (offload %s) at %d frames/chunk: GPU %s%s, host RAM %s", kMemoryTierNames[int(t)],
         offloadArg(o), kSizeLen[c.size], c.fits ? "fits" : "does not fit",
         c.unload && !unload ? " with Unload GPU on" : "", ram ? "fits" : "does not fit");
    if (c.fits && ram) {
      unload = c.unload;
      return t;
    }
  }
  return MemoryTier::Low;
}

RunPlan planRun(const MemoryProbe& p, int chunkMode, bool fp8, MemoryTier tier, Offload offload, int w, int h, int n,
                bool unload, double head, int hold) {
  const int planHold = hold == 0 ? kAutoMaxHold : hold;
  RunPlan r;
  const ChunkChoice cc = chooseChunkSize(p, chunkMode, fp8, tier, offload, w, h, n, unload, head, planHold);
  r.sizeIdx = cc.size, r.unload = cc.unload;
  r.overlap = hold == 0 ? kSizeOverlap[r.sizeIdx] : heldOverlap(r.sizeIdx, hold);
  r.modelFrames = std::min(kSizeLen[r.sizeIdx], heldModelFrames(n, planHold));
  if (hold != 0) {
    r.chunks = planChunks(n, heldChunkLen(r.sizeIdx, hold), r.overlap);
    r.modelFrames = 0;
    for (auto& c : r.chunks) c.hold = hold, r.modelFrames = std::max(r.modelFrames, heldModelFrames(c.len, hold));
  }
  return r;
}

PreflightCheck checkPreflight(const MemoryProbe& p, const std::string& precision, bool fp8, int modelFrames, int w,
                              int h, int clipFrames, MemoryTier tier, bool autoNode, Offload offload, bool diskOK,
                              bool agreed, double head, double simNeed, double simV, double simR, bool& unload) {
  PreflightCheck c;
  c.head = head;
  if (simV > 0.0 || simR > 0.0) {
    char sv[32] = "real", sr[32] = "real";
    if (simV > 0.0) std::snprintf(sv, sizeof sv, "%.1f", simV);
    if (simR > 0.0) std::snprintf(sr, sizeof sr, "%.1f", simR);
    LOGI("preflight: SIMULATION ACTIVE (decision 82, diagnostic): GPU as %s GB, host RAM as %s GB", sv, sr);
  }
  c.est = chunkVramNeed(fp8, tier, offload, w, h, modelFrames, !unload, p.mps);
  c.v = p.vram();
  c.reusable = p.residentGB(c.workerPid);
  c.available = availableGPU(c.v, c.reusable, head);
  if (c.v.ok && simNeed <= 0.0 && !unload) {  // matte-neutral: Unload on before any offer or warning
    const VramNeed unloaded = chunkVramNeed(fp8, tier, offload, w, h, modelFrames, false, p.mps);
    if (effectiveUnload(false, c.est.gb <= c.available, unloaded.gb <= c.available)) {
      LOGI("preflight: %.1f GB with the transformer resident > %.1f GB available, %.1f GB without it: Unload "
           "GPU on for this run", c.est.gb, c.available, unloaded.gb);
      unload = true;
      c.est = unloaded;
    }
  }
  c.need = simNeed > 0.0 ? simNeed : c.est.gb;
  LOGI("preflight: memory %s%s, %s offload %s %dx%d largest chunk %d model frames -> model %dx%dx%d, need %.1f "
       "GB%s; free %.1f + resident %.1f - reserve %.1f = %.1f GB available (nvml %s); disk offload %s",
       kMemoryTierKeys[int(tier)], autoNode ? " (auto)" : "", precision.c_str(), offloadArg(offload), w, h,
       modelFrames, c.est.modelW, c.est.modelH, c.est.modelFrames, c.need, simNeed > 0.0 ? " (simulated)" : "",
       c.v.freeGB, c.reusable, head, c.available, c.v.ok ? "ok" : "unavailable", diskOK ? "allowed" : "off");

  // Decision 82: pinned offload memory cannot be swapped, so a run whose host-RAM need is above what is
  // free now is refused, no question (user, 2026-12-05). The Disk path is checked against its own need.
  c.hr = p.ram();
  c.ramResident = p.residentRamGB();
  auto ramFor = [&](MemoryTier t, Offload o) { return estimateHostRam(t, o, clipFrames, w, h, c.hr.totalGB); };
  c.ramAvailable = c.hr.availableGB + c.ramResident;
  if (offload != Offload::Off) {
    c.ram = ramFor(tier, offload);
    LOGI("preflight: host RAM need %.1f GB (pinned %.1f, worker %.1f, staging %.1f, kept for Flame %.1f); "
         "available %.1f + resident worker %.1f = %.1f of %.1f GB (%s)",
         c.ram.gb, c.ram.pinnedGB, c.ram.workerGB, c.ram.stagingGB, c.ram.reserveGB, c.hr.availableGB,
         c.ramResident, c.ramAvailable, c.hr.totalGB, c.hr.ok ? "ok" : "unavailable");
    c.ramVerdict = ramVerdict(c.ram.gb, c.ramAvailable, c.hr.totalGB, c.hr.ok);
    if (c.ramVerdict != RamVerdict::Fits) {
      const bool total = c.ramVerdict == RamVerdict::ShortTotal;
      LOGW("preflight: host RAM need %.1f GB > %.1f GB %s: refused", c.ram.gb, total ? c.hr.totalGB : c.ramAvailable,
           total ? "total" : "available");
      return c;
    }
    c.diskSlow = offload == Offload::Disk;
  }

  if (c.v.ok && gpuMayNotFit(c.need, c.available)) {
    c.gpuShort = true;
    // Decision 82: GPU-only does not fit but an offloading tier would: offer it, never switch silently.
    // Balanced first (faster), then Low Memory (RAM, or Disk when RAM does not fit and Disk is allowed).
    if (offload == Offload::Off && !p.mps && simNeed <= 0.0 && !agreed) {
      for (MemoryTier t : {MemoryTier::Balanced, MemoryTier::Low}) {
        const Offload o = offloadForTier(t, !c.hr.ok || ramFor(t, Offload::Ram).gb <= c.ramAvailable, diskOK);
        const double gb = chunkVramNeed(true, t, o, w, h, modelFrames, !unload, p.mps).gb;
        if (c.offer == MemoryTier::Fast && !gpuMayNotFit(gb, c.available) &&
            (!c.hr.ok || ramFor(t, o).gb <= c.ramAvailable))
          c.offer = t, c.offerOffload = o, c.offerGB = gb;
      }
      LOGI("preflight: GPU-only needs %.1f > %.1f GB -> offer %s (offload %s, %.1f GB GPU, %.1f GB RAM)", c.need,
           c.available, kMemoryTierKeys[int(c.offer)], offloadArg(c.offerOffload), c.offerGB,
           ramFor(c.offer, c.offerOffload).gb);
    }
    // Who holds the rest: this process (Flame), our resident worker, everyone else (log only).
    double self = 0.0, others = 0.0;
    std::string list;
    int listed = 0;
    for (const auto& gp : queryGpuProcesses()) {
      const double gb = std::max(0.0, gp.usedGB);
      if (gp.pid == unsigned(getpid())) {
        self += gb;
      } else if (gp.pid != c.workerPid) {
        others += gb;
        if (gb >= 0.1 && listed < 4) {
          char b[32];
          std::snprintf(b, sizeof b, " %.1f", gb);
          list += std::string(listed++ ? ", " : "") + gp.name + b;
        }
      }
    }
    LOGW("preflight: GPU %.1f GB total, %.1f free; Flame holds %.1f GB, LTX worker %.1f GB, other apps %.1f GB (%s)",
         c.v.totalGB, c.v.freeGB, self, c.reusable, others, list.c_str());
  }
  return c;
}

std::string preflightJson(const PreflightCheck& c, MemoryTier tier, Offload offload, bool warned, double simV,
                          double simR) {
  char buf[768];
  std::snprintf(buf, sizeof buf,
                "{\"estimate_gb\":%.2f,\"free_gb\":%.2f,\"total_gb\":%.2f,\"resident_gb\":%.2f,"
                "\"reserve_gb\":%.2f,\"model_w\":%d,\"model_h\":%d,\"model_frames\":%d,\"nvml\":%s,"
                "\"warned\":%s,\"memory\":\"%s\",\"offload\":\"%s\",\"ram_need_gb\":%.2f,\"ram_available_gb\":%.2f,"
                "\"sim_vram_gb\":%.2f,\"sim_ram_gb\":%.2f,",
                c.need, c.v.freeGB, c.v.totalGB, c.reusable, c.head, c.est.modelW,
                c.est.modelH, c.est.modelFrames, c.v.ok ? "true" : "false", warned ? "true" : "false",
                kMemoryTierKeys[int(tier)], offloadArg(offload), c.ram.gb, c.ramAvailable, simV, simR);
  return std::string(buf) + "\"gpu\":" + jsonStr(c.v.name) + ",\"driver\":" + jsonStr(c.v.driver) + "}";
}

RoiOutcome roiFromScan(const RoiScan& scan, int margin, int W, int H, RoiBox& box) {
  box = {0, 0, W, H};
  if (!scan.alphaVaries) return RoiOutcome::None;
  if (!scan.alpha.any()) return RoiOutcome::Empty;
  box = expandRoi(scan.alpha, margin, W, H);
  return RoiOutcome::Box;
}

std::string roiEmptyMessage() {
  return std::string("The source alpha is empty (nothing above ") + std::to_string(kRoiThreshold).substr(0, 4) +
         " in any frame), so there is no ROI.";
}

std::vector<int> stagedFrames(int n, bool reverse, const std::vector<char>* empty) {
  std::vector<int> out;
  out.reserve(size_t(n));
  for (int s = 0; s < n; ++s) {
    const int f = stagedOffset(s, n, reverse);
    if (!empty || !(*empty)[size_t(f)]) out.push_back(f);
  }
  return out;
}

std::vector<int> segmentLengths(const std::vector<int>& staged) {
  std::vector<int> lens;
  for (size_t s = 0; s < staged.size(); ++s) {
    if (s == 0 || std::abs(staged[s] - staged[s - 1]) != 1)
      lens.push_back(1);
    else
      ++lens.back();
  }
  return lens;
}

std::vector<Chunk> planSegments(const std::vector<int>& segLens, int sizeIdx, int hold, int overlap,
                                const std::vector<double>& motion) {
  std::vector<Chunk> out;
  int start = 0;
  for (int len : segLens) {
    std::vector<Chunk> seg;
    if (hold == 0) {  // motion[start] is the jump from the previous segment: autoHolds ignores motion[0]
      seg = planAutoChunks(autoHolds(std::vector<double>(motion.begin() + start, motion.begin() + start + len)),
                           sizeIdx);
    } else {
      seg = planChunks(len, heldChunkLen(sizeIdx, hold), overlap);
      for (auto& c : seg) c.hold = hold;
    }
    for (auto& c : seg) c.start += start, out.push_back(c);
    start += len;
  }
  return out;
}

int followHash(const FollowPath& p) {
  std::string s = std::to_string(p.w) + "x" + std::to_string(p.h);
  for (size_t f = 0; f < p.x.size(); ++f) s += ";" + std::to_string(p.x[f]) + "," + std::to_string(p.y[f]);
  return int(fnv(s) & 0x7fffffffULL);
}

CropStager::CropStager(const RoiBox& box, int fullW, bool useRoi, bool blackOut, MotionAnalyzer* analyzer)
    : box_(box), useRoi_(useRoi), blackOut_(useRoi && blackOut), analyzer_(analyzer),
      rgb_(size_t(box.w) * 3), mask_(size_t(fullW)) {}

void CropStager::row(int y, const float* srcRow, int comps, uint16_t* out) {
  const int cw = box_.w;
  const float* p = srcRow + size_t(box_.x) * comps;
  for (int x = 0; x < cw; ++x)
    for (int k = 0; k < 3; ++k) rgb_[size_t(x) * 3 + k] = p[size_t(x) * comps + k];
  if (useRoi_ && (blackOut_ || analyzer_)) roiRowAlpha(srcRow, comps, int(mask_.size()), mask_.data());
  // Motion on the picture before Black Out, inside the ROI matte (75).
  if (analyzer_) analyzer_->addRow(y, rgb_.data(), useRoi_ ? mask_.data() + box_.x : nullptr);
  if (blackOut_) {
    for (int x = 0; x < cw; ++x)
      for (int k = 0; k < 3; ++k) rgb_[size_t(x) * 3 + k] *= mask_[size_t(box_.x + x)];
  }
  floatToHalf(rgb_.data(), out, rgb_.size());
}

std::string jsonStr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

bool resolveRange(int in, int out, int clipN, FrameRange& r, std::string& err) {
  if (in > 0 && out > 0 && in > out) {
    err = "Range In (" + std::to_string(in) + ") is after Range Out (" + std::to_string(out) +
          "). Set In to a frame before Out, or both to 0 for the whole clip.";
    return false;
  }
  const int a = std::max(in, 1), b = out > 0 ? std::min(out, clipN) : clipN;
  if (a > b) {
    err = "Range In (" + std::to_string(in) + ") is after the clip's last frame (" + std::to_string(clipN) +
          "). Set In to a frame of the clip, or both to 0 for the whole clip.";
    return false;
  }
  r.first = a - 1, r.n = b - a + 1, r.set = r.n != clipN;
  return true;
}

std::string jsonField(const std::string& j, const std::string& key) {
  const std::string k = "\"" + key + "\": ";
  const auto p = j.find(k);
  if (p == std::string::npos) return "";
  const size_t b = p + k.size();
  if (b < j.size() && j[b] == '"') return j.substr(b + 1, j.find('"', b + 1) - b - 1);
  const auto e = j.find_first_of(",}", b);
  return j.substr(b, e - b);
}

std::string jsonList(const std::string& j, const std::string& key) {
  const std::string k = "\"" + key + "\": [";
  const auto p = j.find(k);
  if (p == std::string::npos) return "";
  const size_t b = p + k.size() - 1;
  int depth = 0;
  for (size_t i = b; i < j.size(); ++i) {
    if (j[i] == '[') ++depth;
    if (j[i] == ']' && --depth == 0) return j.substr(b, i - b + 1);
  }
  return "";
}

int emptyChunkCount(const std::string& status) {
  const std::string l = jsonList(status, "empty_chunks");
  return l.empty() ? 0 : std::max(0, int(std::count(l.begin(), l.end(), '[')) - 1);
}

std::string readFile(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

uint64_t fnv(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ULL;
  return h;
}

std::string licenceHashOf(const std::string& path) {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(fnv(readFile(path))));
  return b;
}

double residentWorkerGBAt(const std::string& socket, unsigned& pid) {
  pid = 0;
  const std::string info = readFile(socket + ".json");
  if (info.empty() || !pidAlive(std::atoi(jsonField(info, "pid").c_str()))) return 0.0;
  pid = unsigned(std::atoi(jsonField(info, "pid").c_str()));
  return std::atof(jsonField(info, "vram_gb").c_str());
}

double residentWorkerRamGBAt(const std::string& socket) {
  const std::string info = readFile(socket + ".json");
  if (info.empty() || !pidAlive(std::atoi(jsonField(info, "pid").c_str()))) return 0.0;
  return std::atof(jsonField(info, "rss_gb").c_str());
}

std::string manifestJson(const ManifestSpec& s) {
  std::ostringstream js;
  js << "{\"job_id\":" << jsonStr(s.jobId) << ",\"node_id\":" << jsonStr(s.nodeId) << ",\"input\":" << jsonStr(s.input)
     << ",\"width\":" << s.width << ",\"height\":" << s.height << ",\"full_width\":" << s.fullWidth
     << ",\"full_height\":" << s.fullHeight;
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
       << ",\"ocio_config\":" << jsonStr(s.ocioConfig) << ",\"seed\":" << s.seed;
  }
  js << ",\"unload\":" << (s.unload ? "true" : "false");  // the run's, so the worker unloads after it
  js << ",\"seconds\":" << s.seconds << ",\"simulate\":" << jsonStr(s.simulate)
     << ",\"precision\":" << jsonStr(s.precision) << ",\"memory\":" << jsonStr(s.memory)
     << ",\"offload\":" << jsonStr(s.offload) << ",\"sim_vram_gb\":" << s.simVramGB << ",\"sim_ram_gb\":" << s.simRamGB
     << ",\"vram\":" << s.vramJson << ",\"flame_pid\":" << s.flamePid << ",\"title\":" << jsonStr(s.title);
  if (s.reverse) js << ",\"reverse\":true";
  if (s.firstFrame != 1) js << ",\"first_frame\":" << s.firstFrame;
  if (!s.roiPath.empty()) {
    js << ",\"roi_path\":[";
    for (size_t f = 0; f < s.roiPath.size(); ++f)
      js << (f ? "," : "") << "[" << s.roiPath[f].first << "," << s.roiPath[f].second << "]";
    js << "]";
  }
  if (!s.frameNumbers.empty()) {
    js << ",\"frame_numbers\":[";
    for (size_t f = 0; f < s.frameNumbers.size(); ++f) js << (f ? "," : "") << s.frameNumbers[f];
    js << "]";
  }
  if (s.emptyRetryOverlap > 0) js << ",\"empty_retry\":{\"overlap\":" << s.emptyRetryOverlap << "}";
  js << "}";
  return js.str();
}

}  // namespace ltxag
