// Decision 82: host-RAM estimate, the memory simulation and the offload VRAM estimate's effect on
// the Auto chunk size (the planner takes the longest size whose need fits).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "chunk_plan.h"
#include "offload.h"
#include "vram_estimate.h"

using namespace ltxag;

static int failures = 0;

static void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

static bool near(double a, double b, double tol = 0.01) { return std::fabs(a - b) <= tol; }

// The plugin's Auto rule (chooseChunkSize) on given numbers.
static int autoSize(bool offload, int w, int h, int frames, double available) {
  for (int s = 0; s < kChunkSizes; ++s) {
    const int f = std::min(kSizeLen[s], frames);
    const double need = offload ? estimateVramNeedOffload(w, h, f).gb : estimateVramNeed(true, w, h, f, false).gb;
    if (need <= available) return s;
  }
  return kChunkSizes - 1;
}

int main() {
  // Host RAM: RAM mode pins every block, Disk only a few slots; staging grows with the clip.
  const RamNeed ram = estimateHostRam(Offload::Ram, 145, 1920, 1080, 64.0);
  const RamNeed disk = estimateHostRam(Offload::Disk, 145, 1920, 1080, 64.0);
  const RamNeed off = estimateHostRam(Offload::Off, 145, 1920, 1080, 64.0);
  std::printf("HD 145 on 64 GB: RAM %.1f (pinned %.1f worker %.1f staging %.1f reserve %.1f), Disk %.1f, Off %.1f\n",
              ram.gb, ram.pinnedGB, ram.workerGB, ram.stagingGB, ram.reserveGB, disk.gb, off.gb);
  check(ram.pinnedGB > 27.0 && disk.pinnedGB < 4.0 && off.pinnedGB == 0.0, "pinned: RAM all blocks, Disk slots");
  check(near(ram.gb, ram.pinnedGB + ram.workerGB + ram.stagingGB + ram.reserveGB), "parts add up");
  check(near(ram.stagingGB, 145 * 1920.0 * 1080 * 8 / 1073741824.0), "staging = fp16 RGB + fp16 matte per pixel");
  check(estimateHostRam(Offload::Ram, 600, 1920, 1080, 64.0).stagingGB > 4 * ram.stagingGB * 0.99,
        "staging covers the whole clip");
  check(near(ram.reserveGB, 6.4) && near(estimateHostRam(Offload::Ram, 1, 64, 64, 16.0).reserveGB, 4.0),
        "reserve for Flame: 10 % of RAM, at least 4 GB");
  // The case that motivated 82 (a 16 GB card, 64 GB RAM, 720p): RAM offload must fit the host.
  check(estimateHostRam(Offload::Ram, 155, 1280, 720, 64.0).gb < 64.0 - 8.0, "720p x 155 RAM offload fits 64 GB");

  // Simulation: a smaller card keeps what others use.
  VramInfo real;
  real.ok = true, real.totalGB = 96.0, real.freeGB = 86.0, real.name = "GPU";
  const VramInfo v16 = simulateVram(real, 16.0);
  check(v16.ok && near(v16.totalGB, 16.0) && near(v16.freeGB, 6.0), "sim VRAM 16: 10 GB in use leaves 6");
  check(near(simulateVram(real, 8.0).freeGB, 0.0), "sim VRAM below what is used: 0 free");
  check(near(simulateVram(real, 0.0).freeGB, 86.0), "sim 0 = real");
  const VramInfo none = simulateVram(VramInfo{}, 12.0);
  check(none.ok && near(none.freeGB, 12.0), "sim VRAM without a GPU: an empty card");
  HostRam hr;
  hr.ok = true, hr.totalGB = 124.0, hr.availableGB = 110.0;
  const HostRam r64 = simulateRam(hr, 64.0);
  check(r64.ok && near(r64.totalGB, 64.0) && near(r64.availableGB, 50.0), "sim RAM 64: 14 GB in use leaves 50");
  check(near(simulateRam(hr, 0.0).availableGB, 110.0), "sim RAM 0 = real");

  // Settings: environment first, then the user config.
  UserConfig cfg;
  cfg["sim_vram_gb"] = "16";
  unsetenv("LTXAG_SIM_VRAM_GB");
  check(near(simSetting("LTXAG_SIM_VRAM_GB", cfg, "sim_vram_gb"), 16.0), "config key");
  setenv("LTXAG_SIM_VRAM_GB", "12", 1);
  check(near(simSetting("LTXAG_SIM_VRAM_GB", cfg, "sim_vram_gb"), 12.0), "env wins");
  setenv("LTXAG_SIM_VRAM_GB", "-3", 1);
  check(near(simSetting("LTXAG_SIM_VRAM_GB", cfg, "sim_vram_gb"), 0.0), "negative = off");
  unsetenv("LTXAG_SIM_VRAM_GB");
  check(near(simSetting("LTXAG_SIM_VRAM_GB", UserConfig{}, "sim_vram_gb"), 0.0), "unset = off");

  // Offload VRAM estimate: far below GPU-only, still growing with the chunk.
  const double offHD145 = estimateVramNeedOffload(1920, 1080, 145).gb;
  std::printf("offload need: HD 33 %.1f, HD 73 %.1f, HD 145 %.1f, 720p 145 %.1f GB\n",
              estimateVramNeedOffload(1920, 1080, 33).gb, estimateVramNeedOffload(1920, 1080, 73).gb, offHD145,
              estimateVramNeedOffload(1280, 720, 145).gb);
  check(offHD145 < estimateVramNeed(true, 1920, 1080, 145, true).gb - 10.0,
        "offload saves the resident block weights (measured 15 GB at HD 145)");
  check(offHD145 <= estimateVramNeed(true, 1920, 1080, 145, false).gb, "never above GPU-only with the transformer released");
  check(estimateVramNeedOffload(1280, 720, 33).gb < estimateVramNeed(true, 1280, 720, 33, false).gb - 10.0,
        "short chunks: offload saves the transformer");
  check(estimateVramNeedOffload(1920, 1080, 33).gb < offHD145, "offload need grows with the chunk");
  check(estimateVramNeedOffload(1920, 1080, 300).modelFrames == 145, "offload: frames capped at 145");

  // Auto chunk size on a 16 GB card (~14.5 GB available): GPU-only can't even take Quarter; with
  // offload the longest that fits is chosen.
  check(estimateVramNeed(true, 1280, 720, 33, false).gb > 14.5, "16 GB: GPU-only 720p Quarter does not fit");
  const int s720 = autoSize(true, 1280, 720, 155, 14.5);
  std::printf("16 GB card, 720p x 155 with offload: Auto -> %d frames\n", kSizeLen[s720]);
  check(s720 == 2, "16 GB card, 720p with offload: Quarter (33)");
  check(autoSize(true, 1280, 720, 155, 17.0) == 1, "720p, 17 GB available: Half (73)");
  check(estimateVramNeedOffload(1920, 1080, 33).gb > 16.0, "HD with offload needs more than a 16 GB card");

  // The decode planner's free-memory floor (bisected upstream planner) against the capped runs:
  // 720p x 33 ran under 12 GB, 720p x 73 failed there with ~10 GB free at its start and ran under
  // 14.5 and 16 GB; HD x 33 failed under 16 GB (nothing held yet).
  const double p720q = decodePlannerFreeGB(1280, 720, 33), p720h = decodePlannerFreeGB(1280, 720, 73);
  const double pHDq = decodePlannerFreeGB(1920, 1080, 33);
  std::printf("planner floor: 720p 33 %.2f, 720p 73 %.2f, HD 33 %.2f GB\n", p720q, p720h, pHDq);
  check(near(p720q, 9.34, 0.1) && pHDq > 16.0 && pHDq < 17.0, "planner floor matches the bisection");
  check(p720h > 10.0 && p720h < 14.0, "720p x 73 floor between the failed and the passed cap");
  check(decodePlannerFreeGB(1280, 720, 41) == decodePlannerFreeGB(1280, 720, 49), "between rows: the next row");
  check(autoSize(true, 1920, 1080, 145, 1000.0) == 0, "plenty of memory: Full");
  check(autoSize(true, 1920, 1080, 145, 0.5) == kChunkSizes - 1, "nothing fits: the smallest");

  std::printf(failures ? "%d failure(s)\n" : "test_offload: all checks passed\n", failures);
  return failures ? 1 : 0;
}
