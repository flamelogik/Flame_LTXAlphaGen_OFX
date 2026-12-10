// Decision 82: host-RAM estimate, the memory simulation and the offload VRAM estimate's effect on
// the Auto chunk size (the planner takes the longest size whose need fits).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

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
static int autoSize(bool offload, int w, int h, int frames, double available, bool low = false) {
  for (int s = 0; s < kChunkSizes; ++s) {
    const int f = std::min(kSizeLen[s], frames);
    const double need =
        offload ? estimateVramNeedOffload(w, h, f, low).gb : estimateVramNeed(true, w, h, f, false).gb;
    if (need <= available) return s;
  }
  return kChunkSizes - 1;
}

int main() {
  // Host RAM: RAM mode pins every block, Disk only a few slots; staging grows with the clip.
  const RamNeed ram = estimateHostRam(MemoryTier::Balanced, Offload::Ram, 145, 1920, 1080, 64.0);
  const RamNeed disk = estimateHostRam(MemoryTier::Low, Offload::Disk, 145, 1920, 1080, 64.0);
  const RamNeed off = estimateHostRam(MemoryTier::Fast, Offload::Off, 145, 1920, 1080, 64.0);
  std::printf("HD 145 on 64 GB: RAM %.1f (pinned %.1f worker %.1f staging %.1f reserve %.1f), Disk %.1f, Off %.1f\n",
              ram.gb, ram.pinnedGB, ram.workerGB, ram.stagingGB, ram.reserveGB, disk.gb, off.gb);
  check(ram.pinnedGB > 27.0 && disk.pinnedGB < 4.0 && off.pinnedGB == 0.0, "pinned: RAM all blocks, Disk slots");
  check(near(ram.gb, ram.pinnedGB + ram.workerGB + ram.stagingGB + ram.reserveGB), "parts add up");
  check(near(ram.stagingGB, 145 * 1920.0 * 1080 * 8 / 1073741824.0), "staging = fp16 RGB + fp16 matte per pixel");
  check(estimateHostRam(MemoryTier::Balanced, Offload::Ram, 600, 1920, 1080, 64.0).stagingGB > 4 * ram.stagingGB * 0.99,
        "staging covers the whole clip");
  check(near(ram.reserveGB, 6.4) &&
            near(estimateHostRam(MemoryTier::Balanced, Offload::Ram, 1, 64, 64, 16.0).reserveGB, 4.0),
        "reserve for Flame, Balanced: 10 % of RAM, at least 4 GB");
  check(near(estimateHostRam(MemoryTier::Low, Offload::Ram, 33, 1920, 1080, 64.0).reserveGB, 0.25) &&
            near(disk.reserveGB, 0.25),
        "reserve for Flame, Low Memory (RAM and Disk): 0.25 GB");
  // The case that motivated 82 (a 16 GB card, 64 GB RAM, 720p): RAM offload must fit the host.
  check(estimateHostRam(MemoryTier::Balanced, Offload::Ram, 155, 1280, 720, 64.0).gb < 64.0 - 8.0, "720p x 155 RAM offload fits 64 GB");

  // Simulation: a smaller card keeps what others use.
  VramInfo real;
  real.ok = true, real.totalGB = 96.0, real.freeGB = 86.0, real.name = "GPU";
  const VramInfo v16 = simulateVram(real, 16.0);
  check(v16.ok && near(v16.totalGB, 16.0) && near(v16.freeGB, 6.0), "sim VRAM 16: 10 GB in use leaves 6");
  check(near(simulateVram(real, 8.0).freeGB, 0.0), "sim VRAM below what is used: 0 free");
  check(near(simulateVram(real, 0.0).freeGB, 86.0), "sim 0 = real");
  {  // an idle resident worker of 37 GB on a simulated 12 GB card must not make 34 GB "available"
    VramInfo full;
    full.ok = true, full.totalGB = 95.0, full.freeGB = 0.0;
    check(near(availableGPU(simulateVram(full, 12.0), 37.0, 2.7), 12.0 - 2.7), "resident credit capped at the simulated total");
    VramInfo r;
    r.ok = true, r.totalGB = 95.0, r.freeGB = 60.0;
    check(near(availableGPU(r, 20.0, 2.7), 80.0 - 2.7), "real card: free + resident");
    check(near(availableGPU(VramInfo(), 0.0, 2.0), -2.0), "no GPU numbers: unchanged");
  }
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
  std::printf("16 GB card, 720p x 155 Balanced: Auto -> %d frames\n", kSizeLen[s720]);
  check(s720 == 1, "16 GB card, 720p Balanced: Half (73)");
  check(autoSize(true, 1280, 720, 155, 13.0) == 2, "720p, 13 GB available: Quarter (33)");
  check(autoSize(true, 1920, 1080, 155, 14.5) == 2, "16 GB card, HD Balanced: Quarter (with the native decode plan)");

  // Low Memory: the least a chunk ran with under torch caps (A/B 2026-12-05, RAM offload, fp8): HD x 33
  // ran under 8 GB (7.6 GB on the card), HD x 73 under 16 but not 12, 720p x 145 not under 10. The
  // estimate stays above every run that worked and above the caps that failed.
  const double lowHDq = estimateVramNeedOffload(1920, 1080, 33, true).gb;
  const double lowHDh = estimateVramNeedOffload(1920, 1080, 73, true).gb;
  const double low720q = estimateVramNeedOffload(1280, 720, 33, true).gb;
  std::printf("Low Memory need: 720p 33 %.1f, HD 33 %.1f, HD 73 %.1f, 720p 145 %.1f, HD 145 %.1f GB\n", low720q, lowHDq,
              lowHDh, estimateVramNeedOffload(1280, 720, 145, true).gb, estimateVramNeedOffload(1920, 1080, 145, true).gb);
  check(lowHDq > 7.6 && lowHDq < 10.5, "Low HD x 33: above the 7.6 GB measured, a 10 GB card");
  check(lowHDh > 12.7 && lowHDh < 17.5, "Low HD x 73: between the failed 12 GB and the passed 16 GB cap");
  check(estimateVramNeedOffload(1280, 720, 145, true).gb > 10.7, "Low 720p x 145: above the failed 10 GB cap");
  check(low720q < 8.0, "Low 720p x 33 fits an 8 GB card");
  check(lowHDq < estimateVramNeedOffload(1920, 1080, 33).gb, "Low Memory needs less than Balanced");
  check(autoSize(true, 1920, 1080, 155, 9.5, true) == 2 && autoSize(true, 1920, 1080, 155, 9.5) == 2 &&
            estimateVramNeedOffload(1920, 1080, 33).gb > 9.5,
        "10 GB card, HD: only Low Memory fits (Quarter)");

  // The decode planner's free-memory floor for the native size (the worker's fallback plan; bisected
  // upstream planner, tools/vae_planner_floor.py --native): 720p 33 4.76, 720p 73 5.44, HD 33 6.61,
  // HD 145 9.05 GB (the default 2x plan wanted 9.3 / 12.1 / 16.8 / 26.1).
  const double p720q = decodePlannerFreeGB(1280, 720, 33), p720h = decodePlannerFreeGB(1280, 720, 73);
  const double pHDq = decodePlannerFreeGB(1920, 1080, 33), pHDf = decodePlannerFreeGB(1920, 1080, 145);
  std::printf("planner floor: 720p 33 %.2f, 720p 73 %.2f, HD 33 %.2f, HD 145 %.2f GB\n", p720q, p720h, pHDq, pHDf);
  check(near(p720q, 4.76, 0.1) && near(p720h, 5.44, 0.1) && near(pHDq, 6.61, 0.1) && near(pHDf, 9.05, 0.15),
        "planner floor matches the native bisection");
  check(decodePlannerFreeGB(1280, 720, 41) == decodePlannerFreeGB(1280, 720, 49), "between rows: the next row");

  // Memory tiers: names, keys, the offload each tier runs, the Disk flag.
  check(std::string(kMemoryTierNames[0]) == "Auto" && std::string(kMemoryTierNames[1]) == "Fast (32 GB+)" &&
            std::string(kMemoryTierNames[2]) == "Balanced (16-32 GB)" &&
            std::string(kMemoryTierNames[3]) == "Low Memory (8-16 GB)",
        "tier labels");
  check(memoryTierFromKey("low") == MemoryTier::Low && memoryTierFromKey("balanced") == MemoryTier::Balanced &&
            memoryTierFromKey("fast") == MemoryTier::Fast && memoryTierFromKey("junk") == MemoryTier::Auto,
        "tier keys round-trip, unknown = Auto");
  check(offloadForTier(MemoryTier::Fast, false, true) == Offload::Off &&
            offloadForTier(MemoryTier::Balanced, false, true) == Offload::Ram &&
            offloadForTier(MemoryTier::Low, true, true) == Offload::Ram &&
            offloadForTier(MemoryTier::Low, false, true) == Offload::Disk &&
            offloadForTier(MemoryTier::Low, false, false) == Offload::Ram,
        "Fast GPU-only, Balanced RAM, Low RAM or (RAM short, Disk allowed) Disk; never Disk without the flag");
  unsetenv("LTXAG_OFFLOAD_DISK");
  UserConfig flag;
  check(!diskOffloadAllowed(flag, false) && diskOffloadAllowed(flag, true), "Disk: off in release, on in dev builds");
  flag["offload_disk"] = "1";
  check(diskOffloadAllowed(flag, false), "config offload_disk=1 turns it on");
  setenv("LTXAG_OFFLOAD_DISK", "0", 1);
  check(!diskOffloadAllowed(flag, true), "LTXAG_OFFLOAD_DISK=0 wins, even in a dev build");
  setenv("LTXAG_OFFLOAD_DISK", "1", 1);
  check(diskOffloadAllowed(UserConfig{}, false), "LTXAG_OFFLOAD_DISK=1 turns it on");
  unsetenv("LTXAG_OFFLOAD_DISK");
  check(autoSize(true, 1920, 1080, 145, 1000.0) == 0, "plenty of memory: Full");
  check(autoSize(true, 1920, 1080, 145, 0.5) == kChunkSizes - 1, "nothing fits: the smallest");

  // Per-run overrides (ofx/MEMORY.md): Unload GPU off that does not fit is turned on for the run when that
  // fits, before any offer of a higher tier; an explicit Chunk Size is never changed.
  {
    check(effectiveUnload(true, false, false) && effectiveUnload(true, true, true), "node Unload on: stays on");
    check(!effectiveUnload(false, true, true), "fits resident: the node's Unload off stays");
    check(effectiveUnload(false, false, true), "fits only unloaded: on for this run");
    check(!effectiveUnload(false, false, false), "fits neither: off (the preflight offers or warns)");
    // GPU-only needs per size (Full, Half, Quarter), resident and unloaded.
    auto needs = [](bool fp8, int w, int h, bool resident, double* out) {
      for (int s = 0; s < kChunkSizes; ++s) out[s] = estimateVramNeed(fp8, w, h, kSizeLen[s], resident).gb;
    };
    double res[kChunkSizes], unl[kChunkSizes];
    // A simulated 32 GB card (Flame holds 2 GB of it, reserve 1): fp8 HD Quarter needs 32.5 GB with the
    // transformer resident, 25.4 without.
    VramInfo real;
    real.ok = true, real.totalGB = 95.0, real.freeGB = 93.0;
    const double small = availableGPU(simulateVram(real, 32.0), 0.0, 1.0);
    needs(true, 1920, 1080, true, res);
    needs(true, 1920, 1080, false, unl);
    check(res[2] > small && unl[2] <= small, "32 GB sim: Quarter fits only unloaded");
    ChunkChoice c = chooseChunk(3, res, unl, small, true, false);
    check(c.size == 2 && c.fits && c.unload, "32 GB sim, Quarter, Unload off: Quarter, on for this run");
    c = chooseChunk(0, res, unl, small, true, false);
    check(c.size == 2 && c.fits && c.unload, "32 GB sim, Auto, Unload off: Quarter, on for this run");
    c = chooseChunk(1, res, unl, small, true, false);
    check(c.size == 0 && !c.fits && !c.unload, "32 GB sim, explicit Full: kept, not fitting, Unload stays off");
    c = chooseChunk(3, res, unl, small, true, true);
    check(c.size == 2 && c.fits && c.unload, "Unload on: unchanged");
    // A real 96 GB card with Flame holding 40 GB (reserve 2.7): bf16 HD Half needs 56.7 resident, 48.7 not.
    VramInfo big;
    big.ok = true, big.totalGB = 95.0, big.freeGB = 56.0;
    const double avail = availableGPU(big, 0.0, 2.7);
    needs(false, 1920, 1080, true, res);
    needs(false, 1920, 1080, false, unl);
    c = chooseChunk(2, res, unl, avail, true, false);
    check(c.size == 1 && c.fits && c.unload, "96 GB, bf16 Half, Unload off: on for this run");
    c = chooseChunk(1, res, unl, avail, true, false);
    check(c.size == 0 && !c.fits && !c.unload, "96 GB, bf16 Full: fits neither way, Unload stays off");
    c = chooseChunk(0, res, unl, avail, true, false);
    check(c.size == 2 && c.fits && !c.unload, "96 GB, bf16 Auto: Quarter fits resident, Unload stays off");
    // An idle resident worker (37 GB) counts, capped at the card; with plenty, nothing changes.
    big.freeGB = 20.0;
    c = chooseChunk(2, res, unl, availableGPU(big, 37.0, 2.7), true, false);
    check(c.size == 1 && c.fits && c.unload, "idle resident worker credited: same result");
    c = chooseChunk(2, res, unl, 200.0, true, false);
    check(c.fits && !c.unload, "plenty of memory: Unload stays off");
    // Offload estimates do not depend on Unload: never changed there.
    double off[kChunkSizes];
    for (int s = 0; s < kChunkSizes; ++s) off[s] = estimateVramNeedOffload(1920, 1080, kSizeLen[s]).gb;
    c = chooseChunk(3, off, off, 5.0, true, false);
    check(!c.fits && !c.unload, "offload: Unload untouched");
    c = chooseChunk(0, res, unl, 0.0, false, false);
    check(c.size == 0 && c.fits && !c.unload, "no GPU numbers: Full, unchanged");
  }

  // Host-RAM verdict (ofx/MEMORY.md): above free = refused (no question); above the total too = ShortTotal.
  {
    check(ramVerdict(40.0, 50.0, 64.0, true) == RamVerdict::Fits, "need below free: fits");
    check(ramVerdict(40.0, 40.0, 64.0, true) == RamVerdict::Fits, "need exactly free: fits");
    check(ramVerdict(40.0, 30.0, 64.0, true) == RamVerdict::ShortNow, "between free and total: refused (now)");
    check(ramVerdict(40.0, 30.0, 32.0, true) == RamVerdict::ShortTotal, "above the total: refused (total)");
    check(ramVerdict(40.0, 0.0, 0.0, false) == RamVerdict::Fits, "no RAM numbers: fits");
    check(ramVerdict(32.0, 10.0, 32.0, true) == RamVerdict::ShortNow, "exactly the total: short now, not total");
    // Simulated machines (the rest of the system uses 14 GB of the real 124): HD x 33, Low Memory.
    HostRam real;
    real.ok = true, real.totalGB = 124.0, real.availableGB = 110.0;
    auto name = [](RamVerdict v) {
      return v == RamVerdict::ShortTotal ? "short total" : v == RamVerdict::ShortNow ? "short now" : "fits";
    };
    // Low Memory's needs (reserve 0.25 GB): HD x 33 RAM 39.8 / Disk 8.8 GB, 720p x 33 RAM 37.9 / Disk 6.9 GB.
    for (int hd : {1, 0}) {
      const int w = hd ? 1920 : 1280, h = hd ? 1080 : 720;
      const RamNeed ram = estimateHostRam(MemoryTier::Low, Offload::Ram, 33, w, h, 64.0);
      const RamNeed disk = estimateHostRam(MemoryTier::Low, Offload::Disk, 33, w, h, 64.0);
      std::printf("     Low %s x 33: RAM need %.2f GB, Disk need %.2f GB\n", hd ? "HD" : "720p", ram.gb, disk.gb);
      check(near(ram.gb, hd ? 39.84 : 37.85, 0.05) && near(disk.gb, hd ? 8.84 : 6.85, 0.05),
            "Low x 33 needs: the reported boundaries");
    }
    for (double sim : {24.0, 32.0, 48.0, 64.0}) {
      const HostRam r = simulateRam(real, sim);
      const RamNeed ram = estimateHostRam(MemoryTier::Low, Offload::Ram, 33, 1920, 1080, r.totalGB);
      const RamNeed disk = estimateHostRam(MemoryTier::Low, Offload::Disk, 33, 1920, 1080, r.totalGB);
      const RamVerdict vr = ramVerdict(ram.gb, r.availableGB, r.totalGB, r.ok);
      const RamVerdict vd = ramVerdict(disk.gb, r.availableGB, r.totalGB, r.ok);
      std::printf("     sim %.0f GB: RAM need %.1f (%s), Disk need %.1f (%s), free %.1f\n", sim, ram.gb, name(vr),
                  disk.gb, name(vd), r.availableGB);
      if (sim <= 32.0) check(vr == RamVerdict::ShortTotal, "24/32 GB machine: RAM offload refused (total)");
      if (sim == 48.0) check(vr == RamVerdict::ShortNow, "48 GB machine, 34 free: RAM offload refused (now)");
      if (sim == 64.0) check(vr == RamVerdict::Fits, "64 GB machine, 50 free: RAM offload fits");
      check(vd == RamVerdict::Fits, "Disk fits from 24 GB (10 free > 8.8)");
    }
  }

  // GPU warning tolerance: 0.4 GB over = no question, 0.6 GB over = the warning / offer.
  check(!gpuMayNotFit(20.4, 20.0) && gpuMayNotFit(20.6, 20.0) && !gpuMayNotFit(19.0, 20.0),
        "GPU warning only above available + 0.5 GB");

  std::printf(failures ? "%d failure(s)\n" : "test_offload: all checks passed\n", failures);
  return failures ? 1 : 0;
}
