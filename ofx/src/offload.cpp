#include "offload.h"

#include <algorithm>
#include <cstdlib>

namespace ltxag {

const char* const kOffloadNames[kOffloadModes] = {"Off", "RAM", "Disk"};

const char* offloadArg(Offload o) {
  switch (o) {
    case Offload::Ram: return "ram";
    case Offload::Disk: return "disk";
    default: return "off";
  }
}

const char* const kMemoryTierNames[kMemoryTiers] = {"Auto", "Fast (32 GB+)", "Balanced (16-32 GB)",
                                                    "Low Memory (8-16 GB)"};
const char* const kMemoryTierKeys[kMemoryTiers] = {"auto", "fast", "balanced", "low"};

MemoryTier memoryTierFromKey(const std::string& key) {
  for (int i = 0; i < kMemoryTiers; ++i)
    if (key == kMemoryTierKeys[i]) return MemoryTier(i);
  return MemoryTier::Auto;
}

Offload offloadForTier(MemoryTier t, bool ramFitsHost, bool diskAllowed) {
  switch (t) {
    case MemoryTier::Balanced: return Offload::Ram;
    case MemoryTier::Low: return !ramFitsHost && diskAllowed ? Offload::Disk : Offload::Ram;
    default: return Offload::Off;
  }
}

bool diskOffloadAllowed(const UserConfig& cfg, bool devBuild) {
  const char* e = std::getenv("LTXAG_OFFLOAD_DISK");
  if (e && *e) return std::string(e) == "1";
  if (cfg.count("offload_disk")) return cfg.at("offload_disk") == "1";
  return devBuild;
}

namespace {
// Measured with tools/offload_measure.sh (fp8, RTX PRO 6000, worker RssAnon, ofx/CLAUDE.md 82):
// GPU-only worker 720p 33/73/145 2.7/3.7/6.5 GB, HD 2.9/8.2/14.6; RAM mode adds 27 GB pinned
// (both sizes), 34 GB while the blocks load; Disk adds 2.2-3.5 GB of pinned slots.
constexpr double kPinnedRam = 34.5;   // 27.5 pinned + 7 while loading (load_state_dict buffers)
constexpr double kPinnedDisk = 3.5;
constexpr double kWorkerBase = 1.5;
constexpr double kWorkerPerMpxFrame = 0.045;  // a chunk's frames and results on the host
constexpr double kStagingBytesPerPixel = 6.0 + 2.0;  // staged fp16 RGB + fp16 matte results
constexpr double kReserveFraction = 0.10, kReserveMin = 4.0;  // for Flame (Balanced)
constexpr double kReserveLow = 0.25;  // Low Memory, both modes (user, 2026-12-05: a last resort for small machines)
}  // namespace

RamNeed estimateHostRam(MemoryTier t, Offload o, int frames, int width, int height, double totalRamGB) {
  RamNeed n;
  const double mpx = double(std::max(width, 1)) * double(std::max(height, 1)) / 1e6;
  n.pinnedGB = o == Offload::Ram ? kPinnedRam : o == Offload::Disk ? kPinnedDisk : 0.0;
  n.workerGB = kWorkerBase + kWorkerPerMpxFrame * mpx * std::min(std::max(frames, 1), 145);
  n.stagingGB = kStagingBytesPerPixel * mpx * 1e6 * std::max(frames, 0) / 1073741824.0;
  n.reserveGB = t == MemoryTier::Low ? kReserveLow : std::max(kReserveMin, kReserveFraction * totalRamGB);
  n.gb = n.pinnedGB + n.workerGB + n.stagingGB + n.reserveGB;
  return n;
}

RamVerdict ramVerdict(double needGB, double availableGB, double totalGB, bool ok) {
  if (!ok) return RamVerdict::Fits;
  if (needGB > totalGB) return RamVerdict::ShortTotal;
  return needGB > availableGB ? RamVerdict::ShortNow : RamVerdict::Fits;
}

double simSetting(const char* env, const UserConfig& cfg, const char* key) {
  const char* e = std::getenv(env);
  double v = 0.0;
  if (e && *e)
    v = std::atof(e);
  else if (cfg.count(key))
    v = std::atof(cfg.at(key).c_str());
  return v > 0.0 ? v : 0.0;
}

VramInfo simulateVram(const VramInfo& real, double simGB) {
  if (simGB <= 0.0) return real;
  VramInfo v = real;
  const double used = real.ok ? std::max(0.0, real.totalGB - real.freeGB) : 0.0;
  v.ok = true;
  v.totalGB = simGB;
  v.freeGB = std::max(0.0, simGB - used);
  v.name = (real.ok ? real.name : std::string("no GPU")) + " (simulated " + std::to_string(int(simGB)) + " GB)";
  return v;
}

double availableGPU(const VramInfo& v, double residentGB, double reserveGB) {
  double have = v.freeGB + residentGB;
  if (v.ok) have = std::min(have, v.totalGB);
  return have - reserveGB;
}

bool effectiveUnload(bool nodeUnload, bool fitsResident, bool fitsUnloaded) {
  return nodeUnload || (!fitsResident && fitsUnloaded);
}

ChunkChoice chooseChunk(int mode, const double* needResident, const double* needUnloaded, double available,
                        bool haveGpu, bool nodeUnload) {
  auto pick = [&](const double* need) {
    ChunkChoice c;
    if (mode > 0) {
      c.size = mode - 1;
      c.fits = !haveGpu || need[c.size] <= available;
      return c;
    }
    if (!haveGpu) return c;
    for (int s = 0; s < kChunkSizes; ++s)
      if (need[s] <= available) {
        c.size = s;
        return c;
      }
    c.size = kChunkSizes - 1, c.fits = false;
    return c;
  };
  ChunkChoice c = pick(nodeUnload ? needUnloaded : needResident);
  c.unload = nodeUnload;
  if (!c.fits && !nodeUnload) {
    ChunkChoice u = pick(needUnloaded);
    if (effectiveUnload(false, false, u.fits)) c = u, c.unload = true;
  }
  return c;
}

HostRam simulateRam(const HostRam& real, double simGB) {
  if (simGB <= 0.0) return real;
  HostRam r = real;
  const double used = real.ok ? std::max(0.0, real.totalGB - real.availableGB) : 0.0;
  r.ok = true;
  r.totalGB = simGB;
  r.availableGB = std::max(0.0, simGB - used);
  return r;
}

}  // namespace ltxag
