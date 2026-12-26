// Planning a Process run: memory tier, chunk size, chunks, the preflight numbers, staging rows and the job
// manifest. Shared by the plugin (plugin.cpp process()) and the headless CLI (cli/ltxag_run.cpp), so both
// plan, stage and describe a run the same way for the same settings. No OFX, no dialogs: the callers word
// and ask (plugin: Yes/No in Flame; CLI: refuses where the plugin would ask). Design: ofx/MEMORY.md (34, 56,
// 82), ofx/CLAUDE.md (61-63, 74, 75), cli/CLAUDE.md.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "chunk_plan.h"
#include "motion.h"
#include "offload.h"
#include "platform.h"
#include "roi.h"
#include "user_config.h"
#include "vram_estimate.h"

namespace ltxag {

// Live memory views, queried afresh by every call below (as the plugin always did). Plugin: NVML and
// /proc/meminfo (with the diagnostic simulation) plus the Flame user's resident worker; CLI: the same with
// the CLI's own resident worker in its state folder.
struct MemoryProbe {
  std::function<VramInfo()> vram;
  std::function<HostRam()> ram;
  std::function<double(unsigned& pid)> residentGB;  // GPU memory a live resident worker holds (0: none)
  std::function<double()> residentRamGB;           // its host memory
  bool mps = false;                                // Apple Silicon (decision 65): GPU-only, own estimate
};

// Built-in defaults, overridden by the config (decisions 21, 31, 32, 34): reserve 5 % of the free GPU memory
// (2 GB without numbers); bf16 only if a full HD 145-frame chunk fits in free minus the reserve, else fp8.
struct RunDefaults {
  int precision = 0;  // 0 bf16, 1 fp8
  double headroomGB = 0.0;
  bool unload = true;
  MemoryTier memory = MemoryTier::Auto;  // decision 82
  std::string source;
};
RunDefaults runDefaults(const VramInfo& v, const UserConfig& cfg, bool mps);

// Decision 68: "bf16" runs as "fp16" on a Mac where Setup made the fp16 transformer copy.
std::string effectivePrecisionName(bool fp8, const UserConfig& cfg, bool mps);

// The estimated GPU need of a chunk: GPU-only (34/56; resident = the transformer stays between chunks) or
// with weight offload (82).
VramNeed chunkVramNeed(bool fp8, MemoryTier tier, Offload offload, int w, int h, int modelFrames, bool resident,
                       bool mps);

// Decision 61: Chunk Size `mode` (0 Auto, else the fixed size mode-1) against the available memory; with
// Unload on for this run if it fits only that way (82, ofx/MEMORY.md "Per-run overrides").
ChunkChoice chooseChunkSize(const MemoryProbe& p, int mode, bool fp8, MemoryTier tier, Offload offload, int w, int h,
                            int frames, bool unload, double head, int hold);
// Decision 82: host RAM for an offload mode against what is available (a resident worker's counts).
bool hostRamFits(const MemoryProbe& p, MemoryTier t, Offload o, int clipFrames, int w, int h);
// The offload a tier runs with on this machine (Low Memory: Disk only if RAM does not fit and Disk is allowed).
Offload offloadFor(const MemoryProbe& p, MemoryTier t, int clipFrames, int w, int h, bool diskOK);
// Memory Auto: the first of Fast, Balanced, Low Memory whose GPU estimate and host RAM need both fit
// (`unload` in/out: on for this run if Fast fits only that way); nothing fits: Low Memory.
MemoryTier pickAutoTier(const MemoryProbe& p, int chunkMode, bool fp8, int w, int h, int clipFrames, bool& unload,
                        double head, int hold, bool diskOK);

// The chunk plan for a tier. hold: the Frame Hold (1/2/4/8), or 0 = Auto (75): chunks stay empty until
// the motion is known (planAutoChunks after staging) and the memory is planned at the 4x worst case.
struct RunPlan {
  int sizeIdx = 0;      // kSizeLen index
  int overlap = 0;      // crossfade frames (frameContributions)
  int modelFrames = 0;  // of the largest chunk, holds included: what the preflight checks
  bool unload = true;   // the run's effective Unload GPU
  std::vector<Chunk> chunks;
};
constexpr int kAutoMaxHold = 4;  // Auto Frame Hold never picks more (decision 75)
RunPlan planRun(const MemoryProbe& p, int chunkMode, bool fp8, MemoryTier tier, Offload offload, int w, int h, int n,
                bool unload, double head, int hold);

// The preflight's findings (decisions 34, 56, 82), without any dialog. Logged as the plugin always did.
struct PreflightCheck {
  VramNeed est{0.0, 0, 0, 0};
  double need = 0.0;  // est.gb, or the simulated need
  VramInfo v;
  unsigned workerPid = 0;
  double reusable = 0.0, available = 0.0, head = 0.0;  // head: the reserve for Flame
  HostRam hr;
  double ramResident = 0.0, ramAvailable = 0.0;
  RamNeed ram;                                // offload only
  RamVerdict ramVerdict = RamVerdict::Fits;   // not Fits: refused, no question (82); nothing below is checked
  bool diskSlow = false;                      // Disk offload: a warning (question in Flame)
  bool gpuShort = false;                      // need exceeds available by more than kGpuWarnTolerance
  MemoryTier offer = MemoryTier::Fast;        // with gpuShort: an offloading tier that would fit (Fast = none)
  Offload offerOffload = Offload::Off;
  double offerGB = 0.0;
  bool fits() const { return ramVerdict == RamVerdict::Fits && !diskSlow && !gpuShort; }
};
// precision: the effective name (logs). unload in/out: on for this run when GPU-only fits only that way.
// agreed: the user already accepted a tier switch (no offer). simNeed > 0: a simulated need (dev builds).
PreflightCheck checkPreflight(const MemoryProbe& p, const std::string& precision, bool fp8, int modelFrames, int w,
                              int h, int clipFrames, MemoryTier tier, bool autoNode, Offload offload, bool diskOK,
                              bool agreed, double head, double simNeed, double simV, double simR, bool& unload);
// The manifest's "vram" record (decision 56).
std::string preflightJson(const PreflightCheck& c, MemoryTier tier, Offload offload, bool warned, double simV,
                          double simR);

// Decision 63: the ROI from a scan of the whole clip. None: the alpha is opaque (or absent) in every frame,
// the model sees the whole frame. Empty: the alpha is a matte with nothing above kRoiThreshold (an error).
enum class RoiOutcome { None, Empty, Box };
RoiOutcome roiFromScan(const RoiScan& scan, int margin, int W, int H, RoiBox& box);
std::string roiEmptyMessage();

// Decision 87 (Follow subject). The staged frames: the run's frame offsets in the order the model sees them
// (Reverse, 84), without the frames whose alpha is empty (`empty` per run frame; nullptr = none skipped).
std::vector<int> stagedFrames(int n, bool reverse, const std::vector<char>* empty);
// Lengths of the runs of staged frames that are neighbours in the clip (a skipped frame splits them).
std::vector<int> segmentLengths(const std::vector<int>& staged);
// The chunks of every segment planned on its own and laid end to end in the staged order: a fixed Frame
// Hold as planRun does (planChunks of heldChunkLen, `overlap`), Auto hold (hold 0) from `motion` (per staged
// frame) as process() does after staging. One segment: exactly the plan without segments.
std::vector<Chunk> planSegments(const std::vector<int>& segLens, int sizeIdx, int hold, int overlap,
                                const std::vector<double>& motion);
// Chunk Size in Follow mode: Auto takes Quarter (33): the smallest, so it is also the one that fits if any
// does (#11: long chunks came back empty, 33-frame chunks found the subject).
constexpr int kChunkModeQuarter = 3;
inline int followChunkMode(int mode) { return mode == 0 ? kChunkModeQuarter : mode; }
// The cache key part of a follow path (size, every origin and empty frame), 31 bits.
int followHash(const FollowPath& p);

// One staged row of the crop, as the model sees it: RGB of the crop from the full-width source row, the
// motion (75) on the picture before Black Out inside the ROI matte, then Black Out Outside ROI (the source
// times its alpha, 63), to halves.
class CropStager {
 public:
  CropStager(const RoiBox& box, int fullW, bool useRoi, bool blackOut, MotionAnalyzer* analyzer);
  // srcRow: the full-width source row of crop row y (comps 3 or 4 floats); out: box.w * 3 halves.
  void row(int y, const float* srcRow, int comps, uint16_t* out);
  // Follow subject (87): this frame's crop origin (the size stays).
  void setOrigin(int x, int y) { box_.x = x, box_.y = y; }

 private:
  RoiBox box_;
  bool useRoi_, blackOut_;
  MotionAnalyzer* analyzer_;
  std::vector<float> rgb_, mask_;
};

// Decision 84 (Reverse): the model sees the run's frames last to first. Staged position s (the s-th frame
// the model sees) holds the run's frame stagedOffset(s, n, reverse) (0 = the run's first frame); chunks,
// contributions, motion and the manifest's frame_keys are all in staged order, so each matte still lands
// under its own frame's key. Forward: s itself (the manifest is unchanged).
inline int stagedOffset(int s, int n, bool reverse) { return reverse ? n - 1 - s : s; }

// Decision 85: Range In / Out on a clip of clipN frames. Numbers count from 1 at the clip's first frame (OFX
// time - the clip's first time + 1); 0 = the clip's first (In) / last (Out) frame; clamped to the clip.
struct FrameRange {
  int first = 0;     // offset of the range's first frame from the clip's first frame
  int n = 0;         // frames in the range
  bool set = false;  // narrower than the whole clip
};
// False: no frame is left (In after Out, or In after the clip's end); err says why in plain words.
bool resolveRange(int in, int out, int clipN, FrameRange& r, std::string& err);

std::string jsonStr(const std::string& s);
// Value of "key" in JSON written by Python's json.dump (flat objects; "" if absent).
std::string jsonField(const std::string& j, const std::string& key);
// The raw "[...]" list value of "key" (nested lists included; "" if absent), e.g. job.py's empty_chunks (86).
std::string jsonList(const std::string& j, const std::string& key);
// Decision 86: how many chunks job.py's status reports as empty (its empty_chunks list).
int emptyChunkCount(const std::string& status);
std::string readFile(const std::string& path);
uint64_t fnv(const std::string& s);
// Decision 38: the licence text's hash, stored on acceptance (licence_hash in the config).
std::string licenceHashOf(const std::string& path);
// A live resident worker's GPU / host memory from <socket>.json (decision 56/82; 0 without one).
double residentWorkerGBAt(const std::string& socket, unsigned& pid);
double residentWorkerRamGBAt(const std::string& socket);

// The job manifest worker/job.py reads (worker/CLAUDE.md "Files").
struct ManifestSpec {
  std::string jobId, nodeId, input;
  int width = 0, height = 0, fullWidth = 0, fullHeight = 0, frames = 0;
  bool useRoi = false;
  RoiBox roi{0, 0, 0, 0};
  bool flowMerge = false;
  std::vector<Chunk> chunks;
  int overlap = 0;
  std::vector<std::string> keys;
  std::string cacheRoot, worker, colour, colourTag;
  bool real = false;  // the real worker: worker_python, model and socket fields
  std::string workerPython, modelDir, embeddings, workerSocket, ocioConfig;  // ocioConfig "": the worker's default
  int seed = 1234;
  bool unload = true;
  double seconds = 10.0;
  std::string simulate = "none", precision, memory, offload;
  double simVramGB = 0.0, simRamGB = 0.0;
  std::string vramJson;
  long flamePid = 0;
  std::string title;
  // Decisions 84/85: frame numbers for job.py's messages (the progress window, the empty-chunk warning):
  // staged frame s is frame firstFrame + stagedOffset(s, frames, reverse). Written only when not the
  // default (forward, 1), so the manifest of every earlier setting stays byte-identical.
  bool reverse = false;
  int firstFrame = 1;
  // Decision 87 (Follow subject), written only when set: per staged frame its crop origin (roi_path; `roi`
  // then holds the first one) and the number the user sees (frame_numbers: skipped frames break first_frame's
  // count); emptyRetryOverlap > 0: job.py retries an empty chunk once at half length (empty_retry, with the
  // Chunk Size's base overlap: job.py divides it by the chunk's hold, as heldOverlap does).
  std::vector<std::pair<int, int>> roiPath;
  std::vector<int> frameNumbers;
  int emptyRetryOverlap = 0;
};
std::string manifestJson(const ManifestSpec& s);

}  // namespace ltxag
