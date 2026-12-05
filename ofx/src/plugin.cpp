// LTX Alpha Gen OFX — PROTOTYPE round 3 (CLAUDE.md decisions 35–43).
// - Render never runs the model: it serves mattes from the disk cache, else a faint
//   "no media"-style marker (Flame calls render on its UI thread — Flame test 1).
// - Process stages the clip's frames in stagingDir() and launches a detached job
//   (worker/job.py) with its own progress window and Cancel button.
// - A watcher thread follows the job and nudges Flame to re-render (decision 42, option a:
//   setting params outside an action breaks the OFX threading rules — experiment, toggleable).
// - Layout follows Flame's observed rules: one group = one column of <= 5 rows.
// - Licence + model gating (bypassable only in dev builds). Logging per decision 39.
// Not in the prototype: OCIO (colour space only feeds the cache key), real model, resident worker.

#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>  // TEMP-DIAG
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <typeinfo>
#include <vector>

#include "cache.h"
#include "chunk_plan.h"
#include "motion.h"
#include "offload.h"
#include "env_info.h"
#include "half.h"
#include "log.h"
#include "marker.h"
#include "matte_index.h"
#include "ofxColour.h"
#include "ofxsImageEffect.h"
#include "ofxsSupportPrivate.h"
#include "platform.h"
#include "prep_status.h"
#include "process.h"
#include "roi.h"
#include "transport.h"
#include "user_config.h"
#include "vram_estimate.h"

#ifndef LTXAG_VERSION  // from CMakeLists.txt
#define LTXAG_VERSION "0.0.0"
#endif
#ifndef LTXAG_GIT
#define LTXAG_GIT "unknown"
#endif
#ifndef LTXAG_VERSION_MAJOR  // from CMakeLists.txt LTXAG_VERSION
#define LTXAG_VERSION_MAJOR 0
#define LTXAG_VERSION_MINOR 0
#endif
#ifndef LTXAG_DEV_BUILD
#define LTXAG_DEV_BUILD 0
#endif

namespace {
std::atomic<bool> gProcessing{false};  // a process() call is in progress (any node in this Flame)

using namespace ltxag;

constexpr const char* kPluginId = "com.janklier.ltx.alphagen";
constexpr const char* kPluginLabel = "LTX Alpha Gen";
// Part of every cache key: which worker/model produced a matte (dummy and real never mix).
constexpr const char* kModelVersion = "ltx2.5-alphagen0.9-recipe1";
constexpr const char* kDummyVersion = "dummy-0.3";

// Decision 34(a): bf16 is the built-in default only if a full HD chunk fits (vram_estimate.h).
constexpr int kDefaultCheckW = 1920, kDefaultCheckH = 1080, kDefaultCheckFrames = 145;
// Decision 72: Process refuses a crop whose long side reaches this (every 6K-class format;
// 3840x2176 is measured to work, 6144x3264 fails in the LTX decoder).
constexpr int kMaxLongSide = 6000;

// Input Colour (docs/colour-auto.md): Auto asks the host (OpenFX 1.5 colour management) for the
// source in kAutoColourspace; the worker then applies the fixed ACES 2.0 SDR view, as the old
// dropdown's ACEScg entry did. Bypass: no request, no conversion. Setups store the index.
const char* const kColourModeNames[] = {"Auto", "Bypass"};
constexpr int kColourAuto = 0, kColourBypass = 1;
constexpr const char* kAutoColourspace = "ACEScg";
// Auto: the image output is display-referred (acescgToDisplay, marker.h), decision 76.
constexpr const char* kOutputDisplay = "Rec.1886 Rec.709 - Display";
// The old Input Colour dropdown (until 0.2.1): kept defined and hidden so saved setups load; a
// node saved with a colour space other than Bypass is moved to Auto once (createInstance).
const char* const kLegacyColourSpaces[] = {"Bypass", "ACEScg", "LogC4", "Log3G10", "LogC3", "BMD Film Gen5"};
const char* const kPrecisions[] = {"bf16", "fp8"};
const char* const kSimulations[] = {"none", "oom", "crash", "hang"};
// Chunk Size (decision 61): index 0 is Auto, then chunk_plan.h kSizeLen. Setups store the index.
const char* const kChunkSizeNames[] = {"Auto", "Full (145)", "Half (73)", "Quarter (33)"};
// Merge (decision 62): how overlapping chunks are joined.
const char* const kMergeNames[] = {"Smooth", "Flow Warp"};
// Frame Hold (decisions 74, 75): each frame repeated 1/2/4/8 times for fast motion; Auto (0)
// picks 1/2/4 per chunk from the measured motion. Setups store the index: 8x stays last.
const char* const kFrameHoldNames[] = {"Off", "Auto", "2x", "4x", "8x"};
const int kFrameHolds[] = {1, 0, 2, 4, 8};
constexpr int kAutoMaxHold = 4;

// Params. Column (group) in brackets; see ofx/CLAUDE.md 37/52.
// [Alpha Gen]
constexpr const char* kPColourMode = "inputColour";
constexpr const char* kPProcess = "process";
constexpr const char* kPStatus = "status";
constexpr const char* kPShowMarker = "showMarker";
// [GPU Memory] (with kPMemory below)
constexpr const char* kPPrecision = "precision";
constexpr const char* kPUnload = "unloadAfterRun";
// [Advanced] (Setup tab, with the version label)
constexpr const char* kPHeadroom = "headroomGB";
constexpr const char* kPSaveDefault = "saveAsDefault";
// [Licence] — per user: not saved in setups, mirrored to the user config.
constexpr const char* kPViewLicence = "viewLicence";
constexpr const char* kPAccept = "acceptLicence";
constexpr const char* kPTokenCaption = "tokenCaption";
constexpr const char* kPToken = "hfToken";
constexpr const char* kPDownload = "download";
// [Models] — per user.
constexpr const char* kPModelDir = "modelDir";
constexpr const char* kPExistingDir = "existingModels";
constexpr const char* kPSetupStatus = "setupStatus";
constexpr const char* kPDebugLog = "debugLogging";
constexpr const char* kPCollectLogs = "collectLogs";
// [Chunking]
constexpr const char* kPChunkSize = "chunkSize";
constexpr const char* kPMerge = "mergeMode";
// [Motion]
constexpr const char* kPFrameHold = "frameHold";
// [GPU Memory]
constexpr const char* kPMemory = "memoryTier";  // decision 82: Auto / Fast / Balanced / Low Memory (offload.h)
// [ROI]
constexpr const char* kPRoiMargin = "roiMargin";
constexpr const char* kPRoiMask = "roiMaskOutside";
constexpr const char* kPRoiLimit = "roiLimit";
constexpr const char* kPRoiInfo = "roiInfo";
// [Cache] — per user, except Purge Cache (this node).
constexpr const char* kPCacheDir = "cacheDir";
constexpr const char* kPCacheInfo = "cacheInfo";
constexpr const char* kPPurgeNode = "purgeCache";
constexpr const char* kPPurgeAll = "purgeAll";
// [Prototype] — dev builds only.
constexpr const char* kPSimSeconds = "simSeconds";
constexpr const char* kPSimulate = "simulate";
constexpr const char* kPSimNeed = "simNeedGB";
constexpr const char* kPPython = "pythonPath";
constexpr const char* kPEnforceGate = "enforceGate";
constexpr const char* kPAutoRefresh = "autoRefresh";
constexpr const char* kPUseDummy = "useDummy";
// Hidden.
constexpr const char* kPInitialized = "initialized";
constexpr const char* kPNodeId = "nodeId";
constexpr const char* kPRefreshTick = "refreshTick";
constexpr const char* kPRoiState = "roiState";
constexpr const char* kPColour = "colourSpace";  // the old Input Colour dropdown (hidden)
constexpr const char* kPOffload = "offload";  // the unreleased Off / RAM / Disk dropdown (hidden, 82)

constexpr const char* kTokenCaptionDefault = "Hugging Face token:";

std::string resourcesDir() {
  Dl_info info{};
  if (!dladdr(reinterpret_cast<void*>(&resourcesDir), &info) || !info.dli_fname) return "";
  std::string p = info.dli_fname;  // .../Contents/{Linux-x86-64,MacOS}/LTXAlphaGen.ofx
  p = p.substr(0, p.rfind('/'));
  p = p.substr(0, p.rfind('/'));
  return p + "/Resources";
}

std::string homeDir() {
  const char* h = std::getenv("HOME");
  return h ? h : "/tmp";
}

std::string timeStr(const char* fmt) {
  std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_r(&t, &tm);
  char b[32];
  std::strftime(b, sizeof b, fmt, &tm);
  return b;
}

// "/a/b/" -> "/a/b" (but "/" stays "/").
std::string trimSlashes(std::string p) {
  while (p.size() > 1 && p.back() == '/') p.pop_back();
  return p;
}

std::string fmtGB(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.1f", v);
  return b;
}

uint64_t fnv(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ULL;
  return h;
}

std::string randomId() {
  std::random_device rd;
  char b[9];
  std::snprintf(b, sizeof b, "%08x", rd());
  return b;
}

// Value of "key" in the job status JSON written by Python's json.dump.
std::string jsonField(const std::string& j, const std::string& key) {
  const std::string k = "\"" + key + "\": ";
  const auto p = j.find(k);
  if (p == std::string::npos) return "";
  const size_t b = p + k.size();
  if (b < j.size() && j[b] == '"') return j.substr(b + 1, j.find('"', b + 1) - b - 1);
  const auto e = j.find_first_of(",}", b);
  return j.substr(b, e - b);
}

std::string readFile(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Licence text shown by "View Licence"; its hash is stored on acceptance (decision 38).
std::string licencePath() { return resourcesDir() + "/licence.txt"; }
std::string licenceHash() {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx",
                static_cast<unsigned long long>(fnv(readFile(licencePath()))));
  return b;
}

struct SetupState {
  bool licenceAccepted = false;
  bool modelsReady = false;
  bool ready() const { return licenceAccepted && modelsReady; }
};

SetupState setupState() {
  const UserConfig cfg = loadUserConfig();
  SetupState s;
  s.licenceAccepted = cfg.count("licence_accepted") && cfg.count("licence_hash") &&
                      cfg.at("licence_hash") == licenceHash();
  // Ready = the setup helper finished (models verified, prompt cache built) AND the runtime exists.
  struct stat st {};
  s.modelsReady = cfg.count("models_ready") > 0 && cfg.count("ltx_python") > 0 &&
                  stat(cfg.at("ltx_python").c_str(), &st) == 0;
  return s;
}

// Built-in defaults, overridden by the user config (decisions 21, 31, 32, 34).
struct Defaults {
  int precision = 0;
  double headroomGB = 0.0;
  bool unload = true;
  MemoryTier memory = MemoryTier::Auto;  // decision 82
  std::string source;
};

// Apple Silicon runs the model on PyTorch-MPS (decision 65): bf16 only (MPS has no fp8 dtype)
// and its own memory model (vram_estimate.h).
#ifdef __APPLE__
constexpr bool kMps = true;
#else
constexpr bool kMps = false;
#endif

// Decision 68: on a Mac where Setup made the fp16 copy of the transformer (because fp16 is faster
// there), the Precision choice "bf16" runs as "fp16": same matte (mean difference 0.0002), its
// own cache entries and worker. The dropdown itself stays bf16 / fp8.
std::string effectivePrecision(int prec) {
  if (kMps && prec == 0) {
    const UserConfig cfg = loadUserConfig();
    if (cfg.count("transformer_fp16") && cfg.at("transformer_fp16") == "1") return "fp16";
  }
  return kPrecisions[prec];
}

// Decision 82 diagnostics: $LTXAG_SIM_VRAM_GB / $LTXAG_SIM_RAM_GB, else the user-config keys
// sim_vram_gb / sim_ram_gb: GPU and host memory as on a smaller machine, for preflight, Auto
// chunk size and the defaults (the worker caps itself too). Not for end users; logged loudly.
double simVramGB() { return simSetting("LTXAG_SIM_VRAM_GB", loadUserConfig(), "sim_vram_gb"); }
double simRamGB() { return simSetting("LTXAG_SIM_RAM_GB", loadUserConfig(), "sim_ram_gb"); }
VramInfo vramView() { return simulateVram(queryVram(), simVramGB()); }
HostRam ramView() { return simulateRam(queryHostRam(), simRamGB()); }

Defaults computeDefaults() {
  Defaults d;
  const VramInfo v = vramView();
  d.headroomGB = v.ok ? std::round(v.freeGB * 0.05 * 10.0) / 10.0 : 2.0;
  const double bf16Need =
      estimateVramNeed(false, kDefaultCheckW, kDefaultCheckH, kDefaultCheckFrames, false, kMps).gb;
  d.precision = (!kMps && v.ok && v.freeGB - d.headroomGB < bf16Need) ? 1 : 0;
  std::string src = v.ok ? "built-in (free " + fmtGB(v.freeGB) + " of " + fmtGB(v.totalGB) + " GB)"
                         : "built-in (GPU memory unavailable)";
  const UserConfig cfg = loadUserConfig();
  if (cfg.count("precision")) d.precision = cfg.at("precision") == "fp8" ? 1 : 0;
  if (cfg.count("headroom_gb")) d.headroomGB = std::atof(cfg.at("headroom_gb").c_str());
  if (cfg.count("unload")) d.unload = cfg.at("unload") == "1";
  if (cfg.count("memory")) d.memory = memoryTierFromKey(cfg.at("memory"));
  if (cfg.count("precision") || cfg.count("headroom_gb") || cfg.count("unload") || cfg.count("memory"))
    src += " + user config";
  d.source = src;
  return d;
}

uint64_t hashImage(const OFX::Image& img) {
  const OfxRectI b = img.getBounds();
  const size_t rowBytes = size_t(b.x2 - b.x1) * 4 *
                          (img.getPixelComponents() == OFX::ePixelComponentRGBA ? 4 : 3);
  uint64_t h = 1469598103934665603ULL;
  for (int y = b.y1; y < b.y2; ++y) {
    const auto* row = static_cast<const unsigned char*>(img.getPixelAddress(b.x1, y));
    size_t i = 0;
    for (; i + 8 <= rowBytes; i += 8) {
      uint64_t w;
      std::memcpy(&w, row + i, 8);
      h = (h ^ w) * 1099511628211ULL;
    }
    for (; i < rowBytes; ++i) h = (h ^ row[i]) * 1099511628211ULL;
  }
  return h;
}

int componentsOf(const OFX::Image& img);

// Decision 80: the forgiving signature of a source frame (matte_index.h).
std::vector<float> imageThumb(const OFX::Image& img) {
  const OfxRectI b = img.getBounds();
  return sourceThumb(b.x2 - b.x1, b.y2 - b.y1, componentsOf(img), [&](int y) {
    return static_cast<const float*>(img.getPixelAddress(b.x1, b.y1 + y));
  });
}

std::string jsonStr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

// OpenFX 1.5 colour properties through the raw property suite (the 1.4 Support library has no
// colour calls; same approach as Matte Refine ML, plugin_ml.cpp). A string property's first
// value, or "" when the host does not set it (a host without colour management).
std::string propString(OfxPropertySetHandle h, const char* prop) {
  char* s = nullptr;
  if (!h || OFX::Private::gPropSuite->propGetString(h, prop, 0, &s) != kOfxStatOK || !s) return "";
  return s;
}

HostInfo hostInfo() {
  HostInfo h;
  if (const auto* d = OFX::getImageEffectHostDescription()) {
    h.name = d->hostName;
    h.label = d->hostLabel;
    h.version = d->versionLabel + " (" + std::to_string(d->versionMajor) + "." +
                std::to_string(d->versionMinor) + "." + std::to_string(d->versionMicro) + ")";
    h.background = d->hostIsBackground;
  }
  return h;
}

// What the last Process decided about the ROI, saved with the setup (hidden param roiState).
// Render needs it for the cache key without scanning the clip (decision 63).
struct RoiState {
  bool valid = false;    // a state exists and matches the current ROI settings
  bool active = false;   // the source alpha was a matte: the model saw `box` only
  RoiBox box{0, 0, 0, 0};
  bool mask = false;     // Black Out Outside ROI was on
  std::string settings;  // roiSettings() at that time; a mismatch means "reprocess"
  std::string run;       // decision 80: the run whose matte index render uses ("" = none)
};

std::string formatRoiState(const RoiState& r) {
  char b[160];
  std::snprintf(b, sizeof b, "%d,%d,%d,%d,%d,%d;%s", int(r.active), r.box.x, r.box.y, r.box.w,
                r.box.h, int(r.mask), r.settings.c_str());
  return r.run.empty() ? std::string(b) : b + (";" + r.run);
}

RoiState parseRoiState(const std::string& v) {
  RoiState r;
  int a = 0, k = 0;
  char set[64] = {0}, run[64] = {0};
  // Since decision 80 a ";<run id>" may follow the settings; older states have none.
  if (std::sscanf(v.c_str(), "%d,%d,%d,%d,%d,%d;%63[^;];%63s", &a, &r.box.x, &r.box.y, &r.box.w, &r.box.h,
                  &k, set, run) >= 7) {
    r.valid = true;
    r.active = a != 0;
    r.mask = k != 0;
    r.settings = set;
    r.run = run;
  }
  return r;
}

// True if the image has an alpha channel with any value below 0.99 (a matte, not just opaque).
bool alphaVaries(const OFX::Image& img) {
  if (img.getPixelComponents() != OFX::ePixelComponentRGBA ||
      img.getPixelDepth() != OFX::eBitDepthFloat)
    return false;
  const OfxRectI b = img.getBounds();
  for (int y = b.y1; y < b.y2; ++y) {
    const auto* p = static_cast<const float*>(img.getPixelAddress(b.x1, y));
    for (int x = 0; x < b.x2 - b.x1; ++x)
      if (p[size_t(x) * 4 + 3] < 0.99f) return true;
  }
  return false;
}

int componentsOf(const OFX::Image& img) {
  switch (img.getPixelComponents()) {
    case OFX::ePixelComponentRGBA: return 4;
    case OFX::ePixelComponentRGB: return 3;
    default: return 1;
  }
}

std::atomic<unsigned> gJobSeq{0};

class AlphaGenEffect : public OFX::ImageEffect {
 public:
  explicit AlphaGenEffect(OfxImageEffectHandle handle) : ImageEffect(handle) {
    src_ = fetchClip(kOfxImageEffectSimpleSourceClipName);
    dst_ = fetchClip(kOfxImageEffectOutputClipName);
    chunkSize_ = fetchChoiceParam(kPChunkSize);
    frameHold_ = fetchChoiceParam(kPFrameHold);
    memory_ = fetchChoiceParam(kPMemory);
    legacyOffload_ = fetchChoiceParam(kPOffload);
    merge_ = fetchChoiceParam(kPMerge);
    roiMargin_ = fetchIntParam(kPRoiMargin);
    roiMask_ = fetchBooleanParam(kPRoiMask);
    roiLimit_ = fetchBooleanParam(kPRoiLimit);
    roiState_ = fetchStringParam(kPRoiState);
    roiInfo_ = fetchStringParam(kPRoiInfo);
    colourMode_ = fetchChoiceParam(kPColourMode);
    legacyColour_ = fetchChoiceParam(kPColour);
    status_ = fetchStringParam(kPStatus);
    showMarker_ = fetchBooleanParam(kPShowMarker);
    precision_ = fetchChoiceParam(kPPrecision);
    unload_ = fetchBooleanParam(kPUnload);
    headroom_ = fetchDoubleParam(kPHeadroom);
    accept_ = fetchBooleanParam(kPAccept);
    tokenCaption_ = fetchStringParam(kPTokenCaption);
    token_ = fetchStringParam(kPToken);
    modelDir_ = fetchStringParam(kPModelDir);
    existingDir_ = fetchStringParam(kPExistingDir);
    setupStatus_ = fetchStringParam(kPSetupStatus);
    debugLog_ = fetchBooleanParam(kPDebugLog);
    cacheDir_ = fetchStringParam(kPCacheDir);
    cacheInfo_ = fetchStringParam(kPCacheInfo);
    simSeconds_ = fetchDoubleParam(kPSimSeconds);
    simulate_ = fetchChoiceParam(kPSimulate);
    simNeed_ = fetchDoubleParam(kPSimNeed);
    python_ = fetchStringParam(kPPython);
    enforceGate_ = fetchBooleanParam(kPEnforceGate);
    autoRefresh_ = fetchBooleanParam(kPAutoRefresh);
    useDummy_ = fetchBooleanParam(kPUseDummy);
    initialized_ = fetchBooleanParam(kPInitialized);
    nodeIdParam_ = fetchStringParam(kPNodeId);
    refreshTick_ = fetchIntParam(kPRefreshTick);

    try {
      nodeIdParam_->getValue(nodeId_);
      if (nodeId_.empty()) {
        nodeId_ = randomId();  // saved with the setup; copies of a node share it
        nodeIdParam_->setValue(nodeId_);
      }
      LogScope scope(nodeId_);
      bool init = false;
      initialized_->getValue(init);
      LOGI("createInstance %p: initialized=%d context=%d", static_cast<void*>(this), int(init),
           int(getContext()));
      if (!init) {
        // New node (decision 21): take the current user defaults; a node loaded from a
        // saved setup keeps its own values because it carries initialized=true.
        const Defaults d = computeDefaults();
        precision_->setValue(d.precision);
        headroom_->setValue(d.headroomGB);
        unload_->setValue(d.unload);
        memory_->setValue(int(d.memory));
        // Input Colour: new nodes start on Auto. The param's default is Bypass so that a setup
        // saved before it existed loads as Bypass (the old default); see below for the others.
        colourMode_->setValue(kColourAuto);
        initialized_->setValue(true);
        LOGI("new node: defaults [%s] precision=%s headroom=%.1f unload=%d memory=%s input colour=Auto",
             d.source.c_str(), kPrecisions[d.precision], d.headroomGB, int(d.unload), kMemoryTierKeys[int(d.memory)]);
      } else {
        // A setup saved with the old dropdown on a colour space (not Bypass): it wanted a
        // conversion, so it moves to Auto once; the old param is reset so this runs only once.
        int legacy = 0;
        legacyColour_->getValue(legacy);
        if (legacy > 0) {
          colourMode_->setValue(kColourAuto);
          legacyColour_->setValue(0);
          LOGI("input colour: saved setup had the old Input Colour '%s': now Auto",
               kLegacyColourSpaces[std::min(legacy, 5)]);
        }
        // Decision 82: a setup saved with the unreleased Offload dropdown (Off / RAM / Disk). RAM and
        // Disk become Balanced (weights in RAM): Disk is no longer a choice (Low Memory falls back to
        // it only when the RAM does not fit and Disk is allowed). Reset so this runs once.
        int off = 0;
        legacyOffload_->getValue(off);
        if (off > 0) {
          memory_->setValue(int(MemoryTier::Balanced));
          legacyOffload_->setValue(0);
          if (off == 2)
            LOGW("memory: saved setup had Offload Disk, which is no longer a choice: now Balanced (weights in RAM)");
          else
            LOGI("memory: saved setup had Offload RAM: now Balanced");
        }
      }
      // Per-user values are not stored in setups; mirror them from the user config.
      const UserConfig cfg = loadUserConfig();
      accept_->setValue(setupState().licenceAccepted);
      if (cfg.count("model_dir")) modelDir_->setValue(cfg.at("model_dir"));
      if (cfg.count("existing_models")) existingDir_->setValue(cfg.at("existing_models"));
      cacheDir_->setValue(cacheSettings(cfg).root);
      debugLog_->setValue(logLevel() == LogLevel::Debug);
      refreshSetupUi();
      refreshCacheInfo();
    } catch (const std::exception& e) {
      LOGE("createInstance: setting param values FAILED: %s [%s]", e.what(), typeid(e).name());
    }
  }

  ~AlphaGenEffect() override {
    LogScope scope(nodeId_);
    stopWatcher();
    stopSetupWatcher();
    LOGI("destroyInstance %p", static_cast<void*>(this));
  }

  void getClipPreferences(OFX::ClipPreferencesSetter& prefs) override {
    // Decision 43: ask for a matte-only output. Flame ignores this (test 3: output stays RGBA),
    // so render() also handles RGBA (decision 48). Kept: other hosts may honour it.
    prefs.setClipComponents(*dst_, OFX::ePixelComponentAlpha);
    LOGD("getClipPreferences: output set to Alpha");
  }

  int colourMode() {
    int m = kColourAuto;
    colourMode_->getValue(m);
    return m == kColourBypass ? kColourBypass : kColourAuto;
  }

  // The colourspace the host delivers the Source clip in (OpenFX 1.5 kOfxImageClipPropColourspace,
  // ofxColour.h); "" from a host without colour management.
  std::string deliveredColourspace() {
    return propString(src_->getPropertySet().propSetHandle(), kOfxImageClipPropColourspace);
  }

  // Input Colour (called from the factory's entry after the Support library's GetClipPreferences,
  // whose status is st). Auto requests kAutoColourspace for the Source clip on the out args
  // (OfxImageClipPropPreferredColourspaces_Source, ofxColour.h kOfxImageClipPropPreferredColourspaces;
  // Flame 2027.2 honours it there and refuses it on the clip descriptor: Matte Refine ML,
  // PHASE0_RESULTS.md "Colour probe"). The host reads out args only on kOfxStatOK. Bypass: nothing.
  OfxStatus requestColour(OfxPropertySetHandle out, OfxStatus st) {
    LogScope scope(nodeId_);
    const int mode = colourMode();
    std::string req = "no request";
    if (mode == kColourAuto) {
      const std::string prop = std::string(kOfxImageClipPropPreferredColourspaces) + "_" +
                               kOfxImageEffectSimpleSourceClipName;
      const char* names[] = {kAutoColourspace};
      const OfxStatus s = OFX::Private::gPropSuite->propSetStringN(out, prop.c_str(), 1, names);
      req = std::string("requested '") + kAutoColourspace + "' on " + prop + ": " + OFX::mapStatusToString(s);
      if (st == kOfxStatReplyDefault) st = kOfxStatOK;
    }
    LOGI("colour: clip preferences, Input Colour %s, style '%s', %s; Source clip colourspace now '%s'",
         kColourModeNames[mode],
         getPropertySet().propGetString(kOfxImageEffectPropColourManagementStyle, false).c_str(), req.c_str(),
         deliveredColourspace().c_str());
    return st;
  }

  // GetOutputColourspace (OpenFX 1.5, unknown to the 1.4 Support library): the output is the Source
  // picture with the overlay (decision 48). Auto: display-referred (we convert ACEScg to display before
  // the overlay, so the overlay looks the same on any clip); Bypass: the clip's colourspace is unknown
  // to us, so no picture and no overlay: the matte goes out on both outputs, tagged "Matte" (data). Without an answer Flame mis-tags the Auto picture (looks converted twice;
  // Flame test, 2026-10-27). "" = no answer (host default).
  std::string outputColourspace() {
    LogScope scope(nodeId_);
    if (!src_->isConnected()) return "";
    if (colourMode() == kColourBypass) {  // the image output carries the matte: a data colourspace
      const std::string style = getPropertySet().propGetString(kOfxImageEffectPropColourManagementStyle, false);
      return style == kOfxImageEffectColourManagementOCIO ? "Matte" : "";  // "Matte": Flame's aces2.0 config
    }
    const std::string cs = kOutputDisplay;
    LOGD("colour: output colourspace %s", cs.c_str());
    return cs;
  }

  void changedParam(const OFX::InstanceChangedArgs& args, const std::string& name) override {
    // Flame reports our own setValue() calls back synchronously as changedParam (reason =
    // plugin edit); reacting to those recursed until Flame crashed (Flame test 2). Only user
    // edits are handled, and never re-entrantly.
    if (args.reason != OFX::eChangeUserEdit || inChangedParam_) return;
    struct Guard {
      bool& b;
      explicit Guard(bool& b) : b(b) { b = true; }
      ~Guard() { b = false; }
    } guard(inChangedParam_);
    LogScope scope(nodeId_);
    LOGI("changedParam %s (user) time=%g", name.c_str(), args.time);
    try {
      handleParam(name, args.time);
    } catch (const std::exception& e) {
      LOGE("changedParam %s FAILED: %s [%s]", name.c_str(), e.what(), typeid(e).name());
      throw;
    }
    refreshSetupUi();
  }

  void render(const OFX::RenderArguments& args) override {
    LogScope scope(nodeId_);
    LOGD("render t=%g interactive=%d sequential=%d window=(%d,%d)-(%d,%d)", args.time,
         int(args.interactiveRenderStatus), int(args.sequentialRenderStatus),
         args.renderWindow.x1, args.renderWindow.y1, args.renderWindow.x2, args.renderWindow.y2);
    std::unique_ptr<OFX::Image> out(dst_->fetchImage(args.time));
    if (!out) {
      LOGE("render t=%g: host returned no output image", args.time);
      OFX::throwSuiteStatusException(kOfxStatFailed);
    }
    std::vector<float> matte;
    std::string message, caption;
    bool passThrough = false;  // never processed: source + white matte (decision 71)
    bool failRender = false;   // processed, but no matte: loud marker, then fail the render
    const OfxRectI db = out->getBounds();
    OfxRectI sb = db;
    std::unique_ptr<OFX::Image> src;
    const bool setupRequired = gateClosed();
    if (gateWasClosed_ && !setupRequired) {  // Setup finished in the background since the last look
      LOGI("render: setup is now complete; enabling the node's params");
      refreshSetupUi();
    }
    gateWasClosed_ = setupRequired;

    if (setupRequired) {
      message = "Setup required: see the Licence and Models columns.";
      caption = "SETUP REQUIRED";
    } else {
      src.reset(src_->fetchImage(args.time));
      if (!src) {
        message = "No source image (is the input connected?).";
        caption = "NOT CONNECTED";
      } else if (src->getPixelDepth() != OFX::eBitDepthFloat) {
        message = "Only 32-bit float images are supported.";
        caption = "NOT SUPPORTED";
      } else {
        sb = src->getBounds();
        const int w = sb.x2 - sb.x1, h = sb.y2 - sb.y1;
        const std::string cs = deliveredColourspace();
        const std::string outCs = propString(dst_->getPropertySet().propSetHandle(), kOfxImageClipPropColourspace);
        if (!loggedDeliveredCs_ || cs != lastDeliveredCs_ || outCs != lastOutputCs_) {  // what Flame did
          LOGI("colour: render: Input Colour %s, Source delivered in '%s', output clip tagged '%s'",
               kColourModeNames[colourMode()], cs.c_str(), outCs.c_str());
          lastDeliveredCs_ = cs;
          lastOutputCs_ = outCs;
          loggedDeliveredCs_ = true;
        }
        // Decision 80: a node with a run index takes the matte its last Process made for this
        // frame, whatever the source pixels are now (a denoiser upstream need not repeat them
        // bit for bit); a changed source only adds a note. Without an index (processed before
        // it existed), or with other settings than at Process, the exact key decides, as before.
        const std::string sig = paramSignature(nullptr, src.get());
        const MatteIndex* idx = runIndex();
        if (idx && idx->sig != sig) idx = nullptr;
        std::string key;
        int frame = -1;
        if (!idx) {
          key = matteKey(hashImage(*src), sig);
        } else {
          frame = int(std::lround(args.time)) - idx->first;
          if (frame >= 0 && frame < idx->count()) key = idx->keys[size_t(frame)];
        }
        std::vector<uint16_t> half;
        double diff = -1.0;
        if (!key.empty() && readMatte(cacheRoot(), key, w, h, half)) {
          matte.resize(half.size());
          halfToFloat(half.data(), matte.data(), matte.size());
          applyRoiLimit(*src, matte, w, h);
          if (idx) {
            diff = thumbDifference(idx->thumb(frame), imageThumb(*src).data());
            if (diff > kSourceChangedThreshold) {
              message = "Source changed since Process: the matte may not fit. Press Process to refresh.";
              if (changedLoggedRun_ != indexPath_) {
                LOGW("render t=%g: source differs from Process (difference %.4f > %.4f): matte kept, "
                     "footer note; logged once per run", args.time, diff, kSourceChangedThreshold);
                changedLoggedRun_ = indexPath_;
              }
            }
          }
        } else if (!key.empty() && isPending(cacheRoot(), key)) {
          message = "Processing: this frame is not ready yet.";
          caption = "PROCESSING";
        } else if (!processedBefore()) {
          message = "Not processed: press Process.";
          caption = "NOT PROCESSED";
          passThrough = true;
        } else {
          // Decision 71: this node had mattes, so a miss must not pass silently through a
          // big setup (cache purged or swept, another machine, source or settings changed).
          failRender = true;
          const std::string status = lastJobStatus();
          const std::string state = jsonField(status, "state");
          if (state == "failed") {
            message = "Processing failed: " + jsonField(status, "message") +
                      ". Press Process to try again.";
            caption = "FAILED";
          } else if (state == "cancelled") {
            message = "Processing was cancelled. Press Process to try again.";
            caption = "CANCELLED";
          } else {
            message = "Matte missing: no cached matte for this frame (cache purged, another "
                      "machine, or the source or settings changed since Process). Press Process.";
            caption = "MATTE MISSING";
          }
        }
        LOGD("render t=%g key=%s %s%s source difference %.4f", args.time, key.c_str(),
             matte.empty() ? caption.c_str() : "cache hit", idx ? " (run index)" : "", diff);
      }
    }

    const int w = sb.x2 - sb.x1, h = sb.y2 - sb.y1;  // source frame size (the matte's size)
    const bool realMatte = !matte.empty();  // before drawMarker() fills it with the marker
    if (passThrough) {
      matte.assign(size_t(w) * h, 1.0f);
    } else if (matte.empty()) {
      bool marker = true;
      showMarker_->getValue(marker);
      if (marker || failRender) drawMarker(matte, w, h, caption);
    }
    const bool loud = setupRequired || failRender;  // the marker on the image output too
    // Flame always gives an RGBA output and shows it as an image output plus a matte output
    // (decision 43 attempt failed). Decision 48: the alpha (Flame's matte output) carries the
    // matte or marker. Decision 58: the image is the source with the matte overlaid in magenta
    // at 30% (overlayPixel, marker.h); frames without a matte show the plain source, except
    // SETUP REQUIRED, which shows the marker on the image too (decision 59: a node viewed on its
    // image output must not look like a working pass-through), and a missing matte on a
    // processed node (decision 71). A 1-channel output gets the matte.
    const bool rgbFromSource = src && src->getPixelDepth() == OFX::eBitDepthFloat;
    const OfxRectI& win = args.renderWindow;
    const int comps = dst_->getPixelComponents() == OFX::ePixelComponentRGBA  ? 4
                      : dst_->getPixelComponents() == OFX::ePixelComponentRGB ? 3
                                                                               : 1;
    if (!loggedOutput_) {
      LOGI("render: output components %s (%d channel(s))",
           dst_->getPixelComponentsProperty().c_str(), comps);
      loggedOutput_ = true;
    }
    const bool bypassOut = colourMode() == kColourBypass;  // decision 76: no picture, no overlay
    const bool displayOut = colourMode() == kColourAuto && deliveredColourspace() == kAutoColourspace;
    for (int y = std::max(win.y1, db.y1); y < std::min(win.y2, db.y2); ++y) {
      auto* px = static_cast<float*>(out->getPixelAddress(std::max(win.x1, db.x1), y));
      const int row = (h - 1) - (y - sb.y1);  // OFX is bottom-up, the matte top-down
      for (int x = std::max(win.x1, db.x1); x < std::min(win.x2, db.x2); ++x) {
        const int col = x - sb.x1;
        const bool inside = row >= 0 && row < h && col >= 0 && col < w;
        const float v = (!matte.empty() && inside) ? matte[size_t(row) * w + col] : 0.0f;
        if (comps == 1) {
          *px++ = v;
          continue;
        }
        const float* sp = (rgbFromSource && inside)
                              ? static_cast<const float*>(src->getPixelAddress(x, y))
                              : nullptr;
        if (loud || bypassOut) {
          px[0] = px[1] = px[2] = v;  // the marker, grey on black; Bypass: the matte on both outputs
        } else {
          static const float kBlack[3] = {0.0f, 0.0f, 0.0f};
          float disp[3];
          if (sp && displayOut) {  // Auto: ACEScg to display first, then the overlay (decision 76)
            acescgToDisplay(sp, disp);
            sp = disp;
          }
          overlayPixel(sp ? sp : kBlack, realMatte ? v : 0.0f, px);
        }
        px += 3;
        if (comps == 4) *px++ = v;
      }
    }
    try {
      if (message.empty())  // a hit with a changed source has a message but no caption (80)
        clearPersistentMessage();
      else
        setPersistentMessage(failRender ? OFX::Message::eMessageError : OFX::Message::eMessageWarning,
                             "", message);
    } catch (const std::exception& e) {
      LOGW("render: persistent message FAILED: %s", e.what());
    }
    if (failRender) {  // after filling the output, in case the host shows it anyway
      LOGD("render t=%g: %s, failing the render (decision 71)", args.time, caption.c_str());
      OFX::throwSuiteStatusException(kOfxStatFailed);
    }
  }

 private:
  // Multiply Result by ROI (decision 63): the cached matte times this frame's source alpha.
  // Render-time only, so it can be toggled without reprocessing.
  void applyRoiLimit(const OFX::Image& src, std::vector<float>& matte, int w, int h) {
    bool limit = false;
    roiLimit_->getValue(limit);
    if (!limit) return;
    const RoiState st = currentRoiState();
    if (!st.valid || !st.active) return;
    const OfxRectI b = src.getBounds();
    const int comps = componentsOf(src);
    std::vector<float> row(w);
    for (int r = 0; r < h; ++r) {
      roiRowAlpha(static_cast<const float*>(src.getPixelAddress(b.x1, b.y2 - 1 - r)), comps, w, row.data());
      float* m = matte.data() + size_t(r) * w;
      for (int x = 0; x < w; ++x) m[x] *= row[x];
    }
  }

  // Decision 79: progress in the preparing window; false once its Cancel was pressed.
  bool prepFrame(int pass, int done, int n, std::chrono::steady_clock::time_point t0) {
    if (!prep_) return true;
    if (prep_->cancelled()) return false;
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const PrepLine l = prepFrameLine(pass, done, n, done ? sec / done : 0.0);
    prep_->set(l.frac, l.text);
    return true;
  }

  void prepCancelled() {
    LOGI("process: cancelled in the preparing window");
    if (prep_) prep_->close();
    setIfChanged(status_, "Cancelled");
  }

  // Scans the source's alpha over the whole clip (main thread, like the staging fetch). If the
  // alpha is opaque in every frame there is no ROI and the model sees the whole frame; else the
  // crop box is the union of the matte, grown by the margin (roi.h).
  bool computeRoi(int first, int n, int W, int H, RoiState& out, std::string& err) {
    int margin = 64;
    roiMargin_->getValue(margin);
    roiMask_->getValue(out.mask);
    out.settings = roiSettings();
    out.valid = true;
    out.box = {0, 0, W, H};
    RoiScan scan;
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < n; ++f) {
      if (!prepFrame(0, f, n, t0)) return false;  // Cancel: err stays empty
      std::unique_ptr<OFX::Image> img;
      try {
        img.reset(src_->fetchImage(double(first + f)));
      } catch (const std::exception& e) {
        LOGE("process: fetchImage(%d) threw: %s", first + f, e.what());
      }
      if (!img) {
        err = "Flame did not provide source frame " + std::to_string(first + f) + ".";
        return false;
      }
      if (img->getPixelDepth() != OFX::eBitDepthFloat) {
        err = "Only 32-bit float images are supported.";
        return false;
      }
      const OfxRectI b = img->getBounds();
      if (b.x2 - b.x1 != W || b.y2 - b.y1 != H) {
        err = "Source frames differ in size within the clip.";
        return false;
      }
      const int comps = componentsOf(*img);
      for (int row = 0; row < H; ++row)
        scan.addRow(static_cast<const float*>(img->getPixelAddress(b.x1, b.y2 - 1 - row)), comps, W, row);
    }
    if (!scan.alphaVaries) {
      LOGI("process: source alpha is opaque in all %d frames: no ROI, whole frame", n);
      return true;
    }
    if (!scan.alpha.any()) {
      err = std::string("The source alpha is empty (nothing above ") +
            std::to_string(kRoiThreshold).substr(0, 4) + " in any frame), so there is no ROI.";
      return false;
    }
    out.active = true;
    out.box = expandRoi(scan.alpha, margin, W, H);
    LOGI("process: ROI from source alpha: bounds x %d-%d y %d-%d (union of %d frames), margin %d -> crop "
         "x %d y %d %dx%d of %dx%d, black out outside %d",
         scan.alpha.x0, scan.alpha.x1, scan.alpha.y0, scan.alpha.y1, n, margin, out.box.x,
         out.box.y, out.box.w, out.box.h, W, H, int(out.mask));
    return true;
  }

  void handleParam(const std::string& name, double time) {
    if (name == kPProcess) {
      process(time);
    } else if (name == kPMemory) {
      // Decision 82: Balanced and Low Memory offload weights, fp8 only; the Precision shows it (fp8,
      // disabled in refreshSetupUi) instead of a silent change at Process (34).
      const MemoryTier t = memoryTier();
      if (offloadTier(t)) setPrecisionIfChanged(1);
      LOGI("memory set to %s%s", kMemoryTierNames[int(t)], offloadTier(t) ? ": precision fp8" : "");
    } else if (name == kPPurgeNode) {
      purgeNode();
    } else if (name == kPSaveDefault) {
      saveAsDefault();
    } else if (name == kPViewLicence) {
      std::string err;
      const bool ok = showTextFile("LTX-2.x Licence", licencePath(), cleanEnvironment(), err);
      if (ok)
        LOGI("viewLicence: window opened");
      else
        LOGE("viewLicence: FAILED %s", err.c_str());
    } else if (name == kPAccept) {
      bool v = false;
      accept_->getValue(v);
      UserConfig cfg = loadUserConfig();
      if (v) {
        cfg["licence_accepted"] = timeStr("%Y-%m-%d");
        cfg["licence_hash"] = licenceHash();
      } else {
        cfg.erase("licence_accepted");
        cfg.erase("licence_hash");
      }
      saveUserConfig(cfg);
      LOGI("licence %s (hash %s)", v ? "accepted" : "withdrawn", licenceHash().c_str());
    } else if (name == kPModelDir || name == kPCacheDir || name == kPExistingDir) {
      std::string v;
      (name == kPModelDir ? modelDir_ : name == kPCacheDir ? cacheDir_ : existingDir_)->getValue(v);
      v = trimSlashes(v);
      UserConfig cfg = loadUserConfig();
      cfg[name == kPModelDir ? "model_dir" : name == kPCacheDir ? "cache_dir" : "existing_models"] = v;
      saveUserConfig(cfg);
      LOGI("%s set to %s", name.c_str(), v.c_str());
      refreshCacheInfo();
    } else if (name == kPDebugLog) {
      bool v = false;
      debugLog_->getValue(v);
      UserConfig cfg = loadUserConfig();
      cfg["log_level"] = v ? "debug" : "info";
      saveUserConfig(cfg);
      setLogLevel(v ? LogLevel::Debug : LogLevel::Info);
      LOGI("debug logging %s", v ? "on" : "off");
    } else if (name == kPCollectLogs) {
      collectLogs();
    } else if (name == kPDownload) {
      download();
    } else if (name == kPPurgeAll) {
      const std::string root = cacheRoot();
      const uint64_t freed = purgeAll(root);
      LOGI("purgeAll %s: %.1f MB freed", root.c_str(), freed / 1048576.0);
      refreshCacheInfo();
    }
  }

  bool gateClosed() {
    bool enforce = true;
#if LTXAG_DEV_BUILD
    enforceGate_->getValue(enforce);
#endif
    return enforce && !setupState().ready();
  }

  // Disable everything outside Licence/Models/Cache while setup is incomplete (decision 38).
  void refreshSetupUi() {
    const SetupState st = setupState();
    const bool closed = gateClosed();
    for (const char* p : {kPColourMode, kPProcess, kPShowMarker, kPPurgeNode, kPPrecision, kPUnload,
                          kPHeadroom, kPSaveDefault, kPChunkSize, kPMerge,
                          kPRoiMargin, kPRoiMask, kPRoiLimit, kPMemory}) {
      // Decision 82: Balanced / Low Memory fix the precision at fp8; the tiers are CUDA only.
      const bool on = !closed && !(!std::strcmp(p, kPPrecision) && offloadTier(memoryTier())) &&
                      !(!std::strcmp(p, kPMemory) && kMps);
      try {
        getParam(p)->setEnabled(on);
      } catch (const std::exception& e) {
        LOGW("setEnabled(%s) FAILED: %s", p, e.what());
      }
    }
    // <= 28 characters: Flame cuts text at ~30 (test 2 screenshots).
    setIfChanged(setupStatus_, std::string("Licence: ") + (st.licenceAccepted ? "OK" : "NO") +
                                   " | Models: " + (st.modelsReady ? "OK" : "NO"));
  }

  // Avoids needless host notifications (each setValue is reported back as a change).
  void setIfChanged(OFX::StringParam* p, const std::string& v) {
    try {
      std::string cur;
      p->getValue(cur);
      if (cur != v) p->setValue(v);
    } catch (const std::exception& e) {
      LOGW("setValue FAILED: %s", e.what());
    }
  }

  std::string cacheRoot() { return cacheSettings(loadUserConfig()).root; }

  void refreshCacheInfo() {
    setIfChanged(cacheInfo_, fmtGB(cacheBytes(cacheRoot()) / 1073741824.0) + " GB used");
  }

  bool useDummy() {
    bool dummy = false;
#if LTXAG_DEV_BUILD
    useDummy_->getValue(dummy);
#endif
    return dummy;
  }

  // Decision 82: the node's Memory tier; Fast on macOS (offload is CUDA only: Auto is Fast there).
  MemoryTier memoryTier() {
    int idx = 0;
    memory_->getValue(idx);
    return kMps ? MemoryTier::Fast : MemoryTier(std::min(std::max(idx, 0), kMemoryTiers - 1));
  }
  static bool offloadTier(MemoryTier t) { return t == MemoryTier::Balanced || t == MemoryTier::Low; }

  // The precision a run uses: fp8 with Balanced / Low Memory (82), else the Precision param. Auto
  // follows the param: Process sets it to fp8 when Auto resolves to an offloading tier.
  int precisionIndex() {
    int prec = 0;
    precision_->getValue(prec);
    return offloadTier(memoryTier()) ? 1 : prec;
  }

  void setPrecisionIfChanged(int v) {
    try {
      int cur = 0;
      precision_->getValue(cur);
      if (cur != v) precision_->setValue(v);
    } catch (const std::exception& e) {
      LOGW("setValue(precision) FAILED: %s", e.what());
    }
  }

  int frameHoldIndex() {
    int idx = 0;
    frameHold_->getValue(idx);
    return idx;
  }

  int frameHold() {
    const int idx = frameHoldIndex();
    return kFrameHolds[std::min(std::max(idx, 0), 4)];  // 0 = Auto
  }

  // Decision 63: the ROI box and Black Out Outside ROI change the matte, so they are part of the
  // key (two nodes on one source with different ROIs must not share mattes). Without an ROI (an
  // opaque alpha) the key is the old one, so earlier caches stay valid. Chunk Size and Merge are
  // not in it: Process overwrites the whole clip anyway. With no saved state that matches the
  // current ROI settings, a frame whose alpha is a matte gets "roi=unprocessed" (never a hit).
  // `img` is the frame being keyed; the state is decided by the last Process.
  // Input Colour: Bypass keeps the old key ("cs=Bypass"); Auto keys on the colourspace the host
  // delivered ("cs=Auto:ACEScg", "cs=Auto:" without colour management), which decides the
  // worker's conversion.
  std::string colourKey() {
    return colourMode() == kColourBypass ? std::string("Bypass") : "Auto:" + deliveredColourspace();
  }

  std::string paramSignature(const RoiState* roiOverride = nullptr, const OFX::Image* img = nullptr) {
    const int prec = precisionIndex();  // offload (82) is not in the key: same matte (ofx/CLAUDE.md)
    std::string sig = std::string("v1|cs=") + colourKey() + "|prec=" + effectivePrecision(prec) +
                      "|model=" + (useDummy() ? kDummyVersion : kModelVersion);
    // Decisions 74/75; Off = the old key. Auto: one key part per threshold version.
    const int hold = frameHold();
    if (hold != 1) sig += "|hold=" + (hold == 0 ? std::string(kAutoHoldVersion) : std::to_string(hold));
    const RoiState st = roiOverride ? *roiOverride : currentRoiState();
    if (st.valid) {
      if (st.active)
        sig += "|roi=" + std::to_string(st.box.x) + "," + std::to_string(st.box.y) + "," +
               std::to_string(st.box.w) + "," + std::to_string(st.box.h) + ",k" +
               std::to_string(int(st.mask));
    } else if (img && alphaVaries(*img)) {
      sig += "|roi=unprocessed";
    }
    return sig;
  }

  std::string roiSettings() {
    int margin = 64;
    bool mask = false;
    roiMargin_->getValue(margin);
    roiMask_->getValue(mask);
    return "m" + std::to_string(margin) + "k" + std::to_string(int(mask));
  }

  // The saved ROI state, valid only while the ROI settings still match the ones it was made with.
  RoiState currentRoiState() {
    std::string v;
    roiState_->getValue(v);
    RoiState st = parseRoiState(v);
    if (st.valid && st.settings != roiSettings()) st.valid = false;
    return st;
  }

  // Decision 71: roiState doubles as the record that this node was processed. Every launched
  // Process writes it (since 0.1.3), it is saved with the setup and copied with the node, and
  // Purge Cache (node) clears it.
  bool processedBefore() {
    std::string v;
    roiState_->getValue(v);
    return !v.empty();
  }

  // Decision 80: the matte index of this node's last Process (its run id is in roiState, so a
  // copy shares it until it is processed itself), or null: none recorded (processed before the
  // index existed), removed (Purge, sweep) or unreadable (the exact key decides then). Loaded once
  // per run and kept; render calls this on every frame, so a missing file is checked each time.
  const MatteIndex* runIndex() {
    std::string v;
    roiState_->getValue(v);
    const std::string run = parseRoiState(v).run;
    const std::string path = run.empty() ? std::string() : indexPath(cacheRoot(), run);
    if (path.empty() || access(path.c_str(), F_OK) != 0) {
      index_.reset();
      indexPath_.clear();
      return nullptr;
    }
    if (path != indexPath_) {
      indexPath_ = path;  // a bad file is tried once per run
      index_.reset(new MatteIndex);
      if (readMatteIndex(path, *index_)) {
        LOGI("matte index of run %s: %d frames from t=%d, %dx%d, params %s", run.c_str(), index_->count(),
             index_->first, index_->width, index_->height, index_->sig.c_str());
      } else {
        LOGW("matte index %s unreadable: exact source lookup instead", path.c_str());
        index_.reset();
      }
    }
    return index_.get();
  }

  std::string lastJobStatus() {
    std::string id;
    {
      std::lock_guard<std::mutex> lock(jobMutex_);
      id = lastJobId_;
    }
    return id.empty() ? "" : readFile(cacheRoot() + "/jobs/" + id + ".json");
  }

  std::string pythonPath() {
    std::string p;
    python_->getValue(p);
    return p.empty() ? "/usr/bin/python3" : p;
  }

  void error(const std::string& msg) {
    if (prep_) prep_->close();  // the preparing window must not stay up behind the message (79)
    LOGW("error shown to user: %s", msg.c_str());
    sendMessage(OFX::Message::eMessageError, "", msg);
  }

  std::string workerSocket() { return homeDir() + "/.cache/ltx-alphagen/run/worker.sock"; }

  // Decisions 12/34(c)/56: never silently downgrade. Size-aware estimate from the measurements
  // (vram_estimate.h). A live resident worker's memory counts as available whatever its
  // precision: a matching one is reused, another one is restarted (which frees it). Flame test 1
  // (2026-10-11) showed two false refusals when this only counted a matching precision.
  // Decision 56 (user, 2026-10-11): too little memory is a warning with Yes/No, not a refusal,
  // because the estimate rests on few measurements. The numbers go into the manifest so job.py
  // can log estimate vs actual (logs/vram_stats.csv).
  // GPU memory held by a live resident worker (counts as available whatever its precision).
  double residentWorkerGB(unsigned& pid) {
    pid = 0;
    const std::string info = readFile(workerSocket() + ".json");
    if (info.empty() || !pidAlive(std::atoi(jsonField(info, "pid").c_str()))) return 0.0;
    pid = unsigned(std::atoi(jsonField(info, "pid").c_str()));
    return std::atof(jsonField(info, "vram_gb").c_str());
  }

  // Host memory held by a live resident worker (82): reused or restarted, so it counts as available.
  double residentWorkerRamGB() {
    const std::string info = readFile(workerSocket() + ".json");
    if (info.empty() || !pidAlive(std::atoi(jsonField(info, "pid").c_str()))) return 0.0;
    return std::atof(jsonField(info, "rss_gb").c_str());
  }

  // The estimated GPU need of a chunk: GPU-only (34/56; `resident` = the transformer stays between
  // chunks) or with weight offload (82): Balanced with room for large decode tiles, Low Memory the
  // least it runs with (ofx/MEMORY.md).
  VramNeed vramNeed(bool fp8, MemoryTier tier, Offload offload, int w, int h, int modelFrames, bool resident) {
    return offload != Offload::Off ? estimateVramNeedOffload(w, h, modelFrames, tier == MemoryTier::Low)
                                   : estimateVramNeed(fp8, w, h, modelFrames, resident, kMps);
  }

  // Decision 61: Auto takes the longest chunk size whose estimated need fits the available
  // memory, else the smallest. Without NVML it takes Full. The overlap goes with the size.
  // With a Frame Hold (74) the model frames of a chunk are what counts. With offload (82) every
  // chunk streams all weights on every step, so the cost is per chunk: the longest that fits is
  // also the fastest (the same rule, on the offload estimate). Unload GPU off (`unload` false) that
  // does not fit but would with it on: on for this run (chooseChunk, ofx/MEMORY.md "Per-run overrides").
  ChunkChoice chooseChunkSize(int mode, bool fp8, MemoryTier tier, Offload offload, int w, int h, int frames,
                              bool unload, double head, int hold) {
    const VramInfo v = vramView();
    unsigned pid = 0;
    const double available = availableGPU(v, residentWorkerGB(pid), head);
    double needRes[kChunkSizes], needUnl[kChunkSizes];
    for (int s = 0; s < kChunkSizes; ++s) {
      const int mf = heldModelFrames(std::min(heldChunkLen(s, hold), frames), hold);
      needRes[s] = vramNeed(fp8, tier, offload, w, h, mf, true).gb;
      needUnl[s] = vramNeed(fp8, tier, offload, w, h, mf, false).gb;
      if (mode == 0 && v.ok)
        LOGI("chunk size auto: %d frames/chunk needs %.1f GB (%.1f with the transformer resident; %s, offload %s), "
             "available %.1f GB", kSizeLen[s], needUnl[s], needRes[s], kMemoryTierKeys[int(tier)], offloadArg(offload),
             available);
    }
    return chooseChunk(mode, needRes, needUnl, available, v.ok, unload);
  }

  // Decision 82: host RAM for an offload mode against what is available (a resident worker's counts).
  bool ramFits(MemoryTier t, Offload o, int clipFrames, int w, int h) {
    const HostRam hr = ramView();
    return !hr.ok ||
           estimateHostRam(t, o, clipFrames, w, h, hr.totalGB).gb <= hr.availableGB + residentWorkerRamGB();
  }

  // The offload a tier runs with on this machine (Low Memory: Disk only if RAM does not fit and Disk is allowed).
  Offload offloadFor(MemoryTier t, int clipFrames, int w, int h, bool diskOK) {
    return offloadForTier(t, t != MemoryTier::Low || ramFits(t, Offload::Ram, clipFrames, w, h), diskOK);
  }

  // Decision 82, Memory Auto: the first of Fast, Balanced, Low Memory whose GPU estimate (at the chunk
  // size Chunk Size would take) and host RAM need both fit. Fast is tried with Unload on before a higher
  // tier (`unload` in/out: on for this run if Fast fits only that way). Nothing fits on the GPU: Low
  // Memory, the least demanding, and the preflight asks (GPU or host memory). Disk is asked about too.
  MemoryTier pickAutoTier(int chunkMode, bool fp8, int w, int h, int clipFrames, bool& unload, double head,
                          int hold, bool diskOK) {
    for (MemoryTier t : {MemoryTier::Fast, MemoryTier::Balanced, MemoryTier::Low}) {
      const Offload o = offloadFor(t, clipFrames, w, h, diskOK);
      const ChunkChoice c = chooseChunkSize(chunkMode, t == MemoryTier::Fast ? fp8 : true, t, o, w, h, clipFrames,
                                            unload, head, hold);
      const bool ram = o == Offload::Off || ramFits(t, o, clipFrames, w, h);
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

  enum class Preflight { Go, Cancel, SwitchTier };

  // A tier's name without its GB range, for the dialogs ("Low Memory", "Balanced").
  static std::string tierLabel(MemoryTier t) {
    const std::string n = kMemoryTierNames[int(t)];
    return n.substr(0, n.find(" ("));
  }

  // modelFrames: of the largest chunk, holds included (74/75). clipFrames: all staged frames.
  // tier: what this run uses (Auto resolved). SwitchTier: the user accepted an offloading tier
  // (`switchTo`) instead of a GPU-only run that may not fit (82); the caller applies it and plans again.
  // unload: the run's Unload GPU (in/out): set on for this run when GPU-only fits only that way, before any
  // question (ofx/MEMORY.md "Per-run overrides"). agreed: the user said Yes to a switch, whose question named
  // the remaining issues: no second question (one per Process, user 2026-12-05).
  Preflight preflight(int modelFrames, int w, int h, int clipFrames, MemoryTier tier, Offload offload, bool diskOK,
                      bool agreed, bool& unload, MemoryTier& switchTo, std::string& vramJson) {
    const int prec = precisionIndex();
    double head = 0.0, simNeed = 0.0;
    headroom_->getValue(head);
    simNeed_->getValue(simNeed);
    const bool autoNode = memoryTier() == MemoryTier::Auto;
    const double simV = simVramGB(), simR = simRamGB();
    if (simV > 0.0 || simR > 0.0)
      LOGI("preflight: SIMULATION ACTIVE (decision 82, diagnostic): GPU as %s GB, host RAM as %s GB",
           simV > 0.0 ? fmtGB(simV).c_str() : "real", simR > 0.0 ? fmtGB(simR).c_str() : "real");
    VramNeed est = vramNeed(prec == 1, tier, offload, w, h, modelFrames, !unload);
    const VramInfo v = vramView();
    unsigned workerPid = 0;
    const double reusable = residentWorkerGB(workerPid);
    const double available = availableGPU(v, reusable, head);
    if (v.ok && simNeed <= 0.0 && !unload) {  // matte-neutral: Unload on before any offer or warning
      const VramNeed unloaded = vramNeed(prec == 1, tier, offload, w, h, modelFrames, false);
      if (effectiveUnload(false, est.gb <= available, unloaded.gb <= available)) {
        LOGI("preflight: %.1f GB with the transformer resident > %.1f GB available, %.1f GB without it: Unload "
             "GPU on for this run", est.gb, available, unloaded.gb);
        unload = true;
        est = unloaded;
      }
    }
    const double need = simNeed > 0.0 ? simNeed : est.gb;
    LOGI("preflight: memory %s%s, %s offload %s %dx%d largest chunk %d model frames -> model %dx%dx%d, need %.1f "
         "GB%s; free %.1f + resident %.1f - reserve %.1f = %.1f GB available (nvml %s); disk offload %s",
         kMemoryTierKeys[int(tier)], autoNode ? " (auto)" : "", effectivePrecision(prec).c_str(), offloadArg(offload),
         w, h, modelFrames, est.modelW, est.modelH, est.modelFrames, need, simNeed > 0.0 ? " (simulated)" : "",
         v.freeGB, reusable, head, available, v.ok ? "ok" : "unavailable", diskOK ? "allowed" : "off");

    // The dialogs (user, 2026-12-05): say what does not fit, what is needed and what is available at most; no
    // logic, no breakdown (both stay in the log). A refusal is an error of its own and wins. Everything else that
    // would ask is collected into ONE short Yes/No per Process (the question visible without scrolling): a
    // headline (the issue's own, or "Warnings before processing"), one line per issue, the question, what Yes and
    // No do. With the simulation on, the headline ends "(simulated)". Flame labels the buttons Yes/No.
    const std::string sim = simV > 0.0 || simR > 0.0 ? " (simulated)" : "";
    const std::string tierName = tierLabel(tier);
    const std::string diskSlow = "about 40 minutes per chunk from a typical disk";
    const std::string startQ = "\n\nStart processing anyway?\n(Yes = start. No = cancel.)";

    // Decision 82: pinned offload memory cannot be swapped, so a run whose host-RAM need is above what is
    // free now is refused, no question (user, 2026-12-05). The Disk path is checked against its own need.
    const HostRam hr = ramView();
    const double ramResident = residentWorkerRamGB();
    auto ramFor = [&](MemoryTier t, Offload o) { return estimateHostRam(t, o, clipFrames, w, h, hr.totalGB); };
    const double ramAvailable = hr.availableGB + ramResident;
    struct Issue {
      std::string headline, text, bullet;  // alone: headline + text; with others: the bullet
    };
    std::vector<Issue> issues;
    std::string footer;  // when the host does not ask (decision 56 fallback B)
    RamNeed ram;
    if (offload != Offload::Off) {
      ram = ramFor(tier, offload);
      LOGI("preflight: host RAM need %.1f GB (pinned %.1f, worker %.1f, staging %.1f, kept for Flame %.1f); "
           "available %.1f + resident worker %.1f = %.1f of %.1f GB (%s)",
           ram.gb, ram.pinnedGB, ram.workerGB, ram.stagingGB, ram.reserveGB, hr.availableGB, ramResident,
           ramAvailable, hr.totalGB, hr.ok ? "ok" : "unavailable");
      const RamVerdict verdict = ramVerdict(ram.gb, ramAvailable, hr.totalGB, hr.ok);
      if (verdict != RamVerdict::Fits) {
        const bool total = verdict == RamVerdict::ShortTotal;
        LOGW("preflight: host RAM need %.1f GB > %.1f GB %s: refused", ram.gb, total ? hr.totalGB : ramAvailable,
             total ? "total" : "available");
        // One hint: a node not on Auto (and not already Low Memory, which Auto would refuse too) may fit another
        // mode; otherwise the README (or closing other applications
        // when the computer has enough in total).
        error("Not enough memory for " + tierName + " mode" + sim + "\n\nIt needs about " + fmtGB(ram.gb) +
              " GB of free RAM. This computer has " + fmtGB(hr.totalGB) + " GB" +
              (total ? "" : ", " + fmtGB(ramAvailable) + " GB of it free right now") + ".\n\n" +
              (!autoNode && tier != MemoryTier::Low ? "Try setting Memory to Auto."
                         : total ? "See \"Running with little memory\" in the README."
                                 : "Close other applications and try again."));
        // No footer: the popup says it (a footer for the same event showed as a second dialog in Flame).
        return Preflight::Cancel;
      }
      if (offload == Offload::Disk) {
        issues.push_back({"Low Memory mode will be very slow here",
                          "There is not enough free RAM to hold the model, so it is read from disk: " + diskSlow + ".",
                          "Very slow: the model is read from disk, " + diskSlow + "."});
        footer = "Processing with the model read from disk: very slow.";
      }
    }

    bool warned = false;
    if (v.ok && gpuMayNotFit(need, available)) {
      // Decision 82: GPU-only does not fit but an offloading tier would: offer it, never switch silently.
      // Balanced first (faster), then Low Memory (RAM, or Disk when RAM does not fit and Disk is allowed).
      // offload is Off here, so the offer is the only issue; its No cancels.
      if (offload == Offload::Off && !kMps && simNeed <= 0.0 && !agreed) {
        MemoryTier alt = MemoryTier::Fast;
        Offload altOff = Offload::Off;
        double altGB = 0.0;
        for (MemoryTier t : {MemoryTier::Balanced, MemoryTier::Low}) {
          const Offload o = offloadForTier(t, !hr.ok || ramFor(t, Offload::Ram).gb <= ramAvailable, diskOK);
          const double gb = vramNeed(true, t, o, w, h, modelFrames, !unload).gb;
          if (alt == MemoryTier::Fast && !gpuMayNotFit(gb, available) && (!hr.ok || ramFor(t, o).gb <= ramAvailable))
            alt = t, altOff = o, altGB = gb;
        }
        LOGI("preflight: GPU-only needs %.1f > %.1f GB -> offer %s (offload %s, %.1f GB GPU, %.1f GB RAM)", need,
             available, kMemoryTierKeys[int(alt)], offloadArg(altOff), altGB, ramFor(alt, altOff).gb);
        if (alt != MemoryTier::Fast) {
          if (prep_) prep_->set(0.5, "Memory warning: answer the question in Flame", true);
          const std::string altName = tierLabel(alt);
          std::string msg = "This clip may not fit in " + tierName + " mode" + sim + "\n\nIt needs about " +
                            fmtGB(need) + " GB; " + fmtGB(available) + " GB are free. " + altName +
                            " needs less and is a bit slower.";
          if (altOff == Offload::Disk) msg += " " + altName + " reads the model from disk: " + diskSlow + ".";
          msg += "\n\nSwitch to " + altName + " and process?\n(Yes = switch and process. No = cancel.)";
          const OFX::Message::MessageReplyEnum reply = sendMessage(OFX::Message::eMessageQuestion, "", msg);
          LOGI("preflight: memory tier offered, reply %d (0 OK, 1 Yes, 2 No, 3 Failed)", int(reply));
          if (reply == OFX::Message::eMessageReplyYes) {
            switchTo = alt;
            return Preflight::SwitchTier;
          }
          if (reply == OFX::Message::eMessageReplyNo) return Preflight::Cancel;
        }
      }
      // Who holds the rest: Flame (this process), our resident worker, everyone else (log only).
      double flame = 0.0, others = 0.0;
      std::string list;
      int listed = 0;
      for (const auto& p : queryGpuProcesses()) {
        const double gb = std::max(0.0, p.usedGB);
        if (p.pid == unsigned(getpid())) {
          flame += gb;
        } else if (p.pid != workerPid) {
          others += gb;
          if (gb >= 0.1 && listed < 4) {
            list += std::string(listed++ ? ", " : "") + p.name + " " + fmtGB(gb);
          }
        }
      }
      LOGW("preflight: GPU %.1f GB total, %.1f free; Flame holds %.1f GB, LTX worker %.1f GB, other apps %.1f GB (%s)",
           v.totalGB, v.freeGB, flame, reusable, others, list.c_str());
      issues.push_back({"This clip may not fit in GPU memory",
                        "It needs about " + fmtGB(need) + " GB; at most " + fmtGB(available) + " GB are free.",
                        "May not fit in GPU memory: needs about " + fmtGB(need) + " GB, at most " + fmtGB(available) +
                            " GB free."});
      footer = "Processing although the clip may not fit in GPU memory (need ~" + fmtGB(need) + " GB, available " +
               fmtGB(available) + " GB).";
      warned = true;
    }
    if (!issues.empty()) {
      std::string lines;
      for (const auto& s : issues) lines += "\n- " + s.bullet;
      if (agreed) {
        // The user already said Yes to a switch that named these (82): no second question.
        LOGI("preflight: after the switch, not asked again:%s", lines.c_str());
      } else {
        const std::string msg = issues.size() > 1 ? "Warnings before processing" + sim + "\n" + lines + startQ
                                                  : issues[0].headline + sim + "\n\n" + issues[0].text + startQ;
        if (prep_) prep_->set(0.5, "Memory warning: answer the question in Flame", true);
        const OFX::Message::MessageReplyEnum reply = sendMessage(OFX::Message::eMessageQuestion, "", msg);
        LOGI("preflight: %d warning(s) in one question, reply %d (0 OK, 1 Yes, 2 No, 3 Failed)", int(issues.size()),
             int(reply));
        if (reply == OFX::Message::eMessageReplyNo) return Preflight::Cancel;
        if (reply != OFX::Message::eMessageReplyYes) setPersistentMessage(OFX::Message::eMessageWarning, "", footer);
      }
    }
    char buf[768];
    std::snprintf(buf, sizeof buf,
                  "{\"estimate_gb\":%.2f,\"free_gb\":%.2f,\"total_gb\":%.2f,\"resident_gb\":%.2f,"
                  "\"reserve_gb\":%.2f,\"model_w\":%d,\"model_h\":%d,\"model_frames\":%d,\"nvml\":%s,"
                  "\"warned\":%s,\"memory\":\"%s\",\"offload\":\"%s\",\"ram_need_gb\":%.2f,\"ram_available_gb\":%.2f,"
                  "\"sim_vram_gb\":%.2f,\"sim_ram_gb\":%.2f,",
                  need, v.freeGB, v.totalGB, reusable, head, est.modelW, est.modelH, est.modelFrames,
                  v.ok ? "true" : "false", warned ? "true" : "false", kMemoryTierKeys[int(tier)], offloadArg(offload),
                  ram.gb, ramAvailable,
                  simV, simR);
    vramJson = std::string(buf) + "\"gpu\":" + jsonStr(v.name) + ",\"driver\":" + jsonStr(v.driver) + "}";
    return Preflight::Go;
  }

  // Fetches every frame of the clip during this action and hands them to a detached job.
  // One Process at a time, machine-wide in effect: the flag covers the whole call, including the
  // modal VRAM question that lets Flame deliver a second click (it reached the launch twice,
  // 2026-11-16); the pending markers cover the job after the call returns (a click queued behind
  // the blocked UI thread arrives after it).
  void process(double time) {
    if (gProcessing.exchange(true))
      return error("Process is already running: wait until it has finished or press Cancel in its window.");
    struct Release {
      ~Release() { gProcessing = false; }
    } release;
    if (anyJobActive(cacheRoot(), getpid())) {
      LOGW("process: refused, a job is already active");
      std::string dbg;  // TEMP-DIAG
      if (DIR* dd = opendir((cacheRoot() + "/pending").c_str())) {
        while (const dirent* de = readdir(dd)) {
          if (de->d_name[0] == '.') continue;
          std::ifstream pf(cacheRoot() + "/pending/" + de->d_name);
          int pp = 0; pf >> pp;
          std::ifstream sf("/proc/" + std::to_string(pp) + "/stat");
          std::string sl; std::getline(sf, sl);
          if (dbg.size() < 100) {
            std::ifstream cf("/proc/" + std::to_string(pp) + "/cmdline");
            std::string cl((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            for (auto& ch : cl) if (ch == 0) ch = ' ';
            dbg += " CMD{" + cl.substr(0, 300) + "}";
            if (DIR* pd = opendir("/proc")) {
              while (const dirent* pe = readdir(pd)) {
                if (pe->d_name[0] < '0' || pe->d_name[0] > '9') continue;
                std::ifstream xs(std::string("/proc/") + pe->d_name + "/stat");
                std::string xl; std::getline(xs, xl);
                const size_t rp = xl.rfind(')');
                if (rp == std::string::npos) continue;
                int ppid = 0; char stt = 0; std::sscanf(xl.c_str() + rp + 2, "%c %d", &stt, &ppid);
                if (ppid == pp) {
                  std::ifstream yf(std::string("/proc/") + pe->d_name + "/cmdline");
                  std::string yl((std::istreambuf_iterator<char>(yf)), std::istreambuf_iterator<char>());
                  for (auto& ch : yl) if (ch == 0) ch = ' ';
                  dbg += std::string(" CHILD ") + pe->d_name + " " + stt + " {" + yl.substr(0, 200) + "}";
                }
              }
              closedir(pd);
            }
          }
          dbg += std::string(" [") + de->d_name + " pid=" + std::to_string(pp) + " self=" + std::to_string(getpid()) + " " + sl.substr(0, 60) + "]";
        }
        closedir(dd);
      }
      return error("A job is already running (see its progress window). Wait until it has finished "
                   "or press Cancel there, then press Process again." + dbg);
      return error("A job is already running (see its progress window). Wait until it has finished "
                   "or press Cancel there, then press Process again.");
    }
    if (gateClosed()) return error("Complete the Licence and Models setup first.");
    const UserConfig cfg = loadUserConfig();
    std::string modelDir;
    modelDir_->getValue(modelDir);
    modelDir = trimSlashes(modelDir);  // ".../models/" must not look like another folder (restarts the worker)
    const std::string ltxPython = cfg.count("ltx_python") ? cfg.at("ltx_python") : "";
    if (!useDummy()) {
      struct stat st {};
      if (ltxPython.empty() || stat(ltxPython.c_str(), &st) != 0)
        return error("The LTX runtime is not installed (no ltx_python in " + userConfigPath() + ").");
      if (stat((modelDir + "/diffusion_models").c_str(), &st) != 0)
        return error("No models found in the Model Folder: " + modelDir);
    }
    const OfxRangeD r = src_->getFrameRange();
    const int first = int(std::lround(r.min));
    const int n = int(std::lround(r.max)) - first + 1;
    const OfxRectD rod = src_->getRegionOfDefinition(time);
    const int fullW = int(std::lround(rod.x2 - rod.x1)), fullH = int(std::lround(rod.y2 - rod.y1));
    // job.py needs numpy: the system python3 has it on Rocky 9 but not on macOS, where the job
    // runs under the LTX runtime's own Python (decision 65; Setup is stdlib-only and keeps
    // pythonPath()).
#ifdef __APPLE__
    const std::string jobPython = ltxPython.empty() ? pythonPath() : ltxPython;
#else
    const std::string jobPython = pythonPath();
#endif
    std::string err;

    // Decision 79: fetching the clip twice below freezes Flame for minutes at UHD; a window of
    // its own shows the progress meanwhile and offers Cancel. It closes when this call ends.
    PrepStatus prep(stagingDir(), int(getpid()));
    struct PrepRef {
      PrepStatus*& p;
      ~PrepRef() { p = nullptr; }
    } prepRef{prep_};
    prep.set(0.0, "Preparing " + std::to_string(n) + " frames", true);  // before the window reads it
    if (launchDetached({jobPython, "-I", "-B", resourcesDir() + "/worker/prep_window.py", prep.statusPath(),
                        prep.cancelPath(), std::to_string(getpid()),
                        "LTX Alpha Gen - preparing " + std::to_string(n) + " frames"},
                       cleanEnvironment(), err))
      prep_ = &prep;
    else {
      LOGW("process: preparing window not started: %s", err.c_str());
      err.clear();
    }

    // Decision 63: the crop. Without an alpha matte the box is the whole frame.
    RoiState roi;
    if (!computeRoi(first, n, fullW, fullH, roi, err)) return err.empty() ? prepCancelled() : error(err);
    const bool useRoi = roi.active;
    // Decision 72: no 6K. Checked on what the model sees (the crop), before anything is staged.
    if (std::max(roi.box.w, roi.box.h) >= kMaxLongSide)
      return error(std::string(useRoi ? "The region of interest" : "The frame") + " is " +
                   std::to_string(roi.box.w) + "x" + std::to_string(roi.box.h) +
                   ": too large for the LTX model (6K and above are not supported). Scale the clip "
                   "down before this node and the matte up after it, or give the source an alpha "
                   "that limits the region of interest.");
    int chunkMode = 0, mergeMode = 0;
    bool unload = true;
    double head = 0.0;
    const MemoryTier nodeTier = memoryTier();  // decision 82: Fast on macOS
    MemoryTier tier = nodeTier;
    Offload offload = Offload::Off;
    const bool diskOK = diskOffloadAllowed(cfg, LTXAG_DEV_BUILD);
    int prec = precisionIndex();  // fp8 with Balanced / Low Memory
    if (kMps && prec == 1)  // decision 34: no silent downgrade
      return error("fp8 is not available on Apple Silicon (MPS has no fp8 type): set Precision to bf16.");
    unload_->getValue(unload);
    headroom_->getValue(head);
    chunkSize_->getValue(chunkMode);
    merge_->getValue(mergeMode);
    // Frame Hold (74/75). Auto plans its chunks after staging, from the motion measured while
    // staging; memory is checked before that against the worst case (4x), which bounds any plan.
    const int hold = frameHold();
    const int planHold = hold == 0 ? kAutoMaxHold : hold;
    int sizeIdx = 0, overlap = 0, modelFrames = 0;
    std::vector<Chunk> chunks;
    // Per-run overrides (ofx/MEMORY.md): Unload GPU is matte-neutral; the run turns it on when the plan fits
    // only that way. The param (and Save Default) keep the node's value; the manifest gets the run's.
    bool runUnload = unload;
    // Decision 82: Memory Auto picks the tier now, from the free GPU memory, the host RAM and the crop.
    if (nodeTier == MemoryTier::Auto) {
      tier = pickAutoTier(chunkMode, prec == 1, roi.box.w, roi.box.h, n, runUnload, head, planHold, diskOK);
      if (offloadTier(tier) && prec == 0) {
        // Offloading runs fp8: a bf16 node is not switched silently (34); the preflight offers it.
        LOGI("memory auto: %s fits but needs fp8 (Precision is bf16): GPU-only, the preflight asks",
             kMemoryTierNames[int(tier)]);
        tier = MemoryTier::Fast;
      }
      LOGI("memory auto -> %s", kMemoryTierNames[int(tier)]);
    }
    offload = offloadFor(tier, n, roi.box.w, roi.box.h, diskOK);
    auto plan = [&] {
      const ChunkChoice cc =
          chooseChunkSize(chunkMode, prec == 1, tier, offload, roi.box.w, roi.box.h, n, runUnload, head, planHold);
      sizeIdx = cc.size, runUnload = cc.unload;
      overlap = hold == 0 ? kSizeOverlap[sizeIdx] : heldOverlap(sizeIdx, hold);
      chunks.clear();
      modelFrames = std::min(kSizeLen[sizeIdx], heldModelFrames(n, planHold));
      if (hold != 0) {
        chunks = planChunks(n, heldChunkLen(sizeIdx, hold), overlap);
        modelFrames = 0;
        for (auto& c : chunks) c.hold = hold, modelFrames = std::max(modelFrames, heldModelFrames(c.len, hold));
      }
      LOGI("process: chunk size %s -> %d model frames, overlap %d; frame hold %s; merge %s; memory %s, offload %s, "
           "unload %s", kChunkSizeNames[chunkMode], kSizeLen[sizeIdx], overlap,
           kFrameHoldNames[std::min(4, std::max(0, frameHoldIndex()))], kMergeNames[mergeMode],
           kMemoryTierKeys[int(tier)], offloadArg(offload), runUnload ? "on" : "off");
    };
    plan();
    std::string vramJson;
    MemoryTier switchTo = MemoryTier::Fast;
    Preflight pf =
        preflight(modelFrames, roi.box.w, roi.box.h, n, tier, offload, diskOK, false, runUnload, switchTo, vramJson);
    if (pf == Preflight::SwitchTier) {
      // Decision 82: the user said Yes to an offloading tier. The node shows it (an explicit tier on the
      // node, Auto stays Auto; Precision fp8), so render's cache key and later runs match this one.
      LOGI("process: the user chose memory %s%s; planning again", kMemoryTierNames[int(switchTo)],
           nodeTier == MemoryTier::Auto ? " for this run (node stays Auto)" : " for this node");
      if (nodeTier != MemoryTier::Auto) memory_->setValue(int(switchTo));
      setPrecisionIfChanged(1);
      refreshSetupUi();
      tier = switchTo;
      offload = offloadFor(tier, n, roi.box.w, roi.box.h, diskOK);
      prec = 1;
      runUnload = unload;
      plan();
      pf = preflight(modelFrames, roi.box.w, roi.box.h, n, tier, offload, diskOK, true, runUnload, switchTo, vramJson);
    }
    if (pf != Preflight::Go) return;
    if (runUnload && !unload) {
      LOGI("unload forced on for this run: %s fits only without the resident transformer (the node's Unload GPU "
           "stays off)", kMemoryTierNames[int(tier)]);
      try {
        setPersistentMessage(OFX::Message::eMessageMessage, "",
                             std::string("Unload GPU on for this run: ") + kMemoryTierNames[int(tier)] +
                                 " fits only without the resident model.");
      } catch (const std::exception& e) {
        LOGW("process: persistent message FAILED: %s", e.what());
      }
    }
    if (prep_ && prep_->cancelled()) return prepCancelled();
    const std::string sig = paramSignature(&roi);
    const std::string root = cacheRoot();
    const std::string jobId = std::to_string(getpid()) + "-" + std::to_string(gJobSeq++) + "-" +
                              std::to_string(std::time(nullptr));
    LogScope scope(nodeId_, jobId);
    const std::string input = stagingDir() + "/ltxag_job_" + jobId + "_in.bin";
    LOGI("process: t=%g clip [%d,%d] %d frames, %s chunk(s), params %s", time, first, first + n - 1, n,
         hold == 0 ? "auto" : std::to_string(chunks.size()).c_str(), sig.c_str());

    std::vector<std::string> keys(n);
    int w = 0, h = 0;
    const int cw = roi.box.w, ch = roi.box.h;  // what the model sees
    FrameWriter writer;
    std::vector<float> rgb, maskRow;
    std::vector<uint16_t> frame;
    std::unique_ptr<MotionAnalyzer> analyzer;  // Auto Frame Hold (75)
    if (hold == 0) analyzer.reset(new MotionAnalyzer(cw, ch));
    std::vector<double> motion(n, 0.0);
    std::vector<float> thumbs;  // the run's matte index (80)
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < n; ++f) {
      if (!prepFrame(1, f, n, t0)) {
        writer.close();
        unlink(input.c_str());
        return prepCancelled();
      }
      std::unique_ptr<OFX::Image> img;
      try {
        img.reset(src_->fetchImage(double(first + f)));
      } catch (const std::exception& e) {
        LOGE("process: fetchImage(%d) threw: %s", first + f, e.what());
      }
      if (!img) {
        writer.close();
        unlink(input.c_str());
        return error("Flame did not provide source frame " + std::to_string(first + f) + ".");
      }
      const OfxRectI b = img->getBounds();
      if (f == 0) {
        w = b.x2 - b.x1, h = b.y2 - b.y1;
        LOGI("process: source %dx%d %s depth %d", w, h, img->getPixelComponentsProperty().c_str(),
             int(img->getPixelDepth()));
        if (img->getPixelDepth() != OFX::eBitDepthFloat)
          return error("Only 32-bit float images are supported.");
        if (w != fullW || h != fullH)
          return error("Source frame size differs from the clip's region of definition.");
        if (!writer.open(input, cw, ch, n, err)) {
          unlink(input.c_str());
          return error(err);
        }
        rgb.resize(size_t(cw) * 3);
        maskRow.resize(size_t(w));
        frame.resize(size_t(cw) * ch * 3);
      } else if (b.x2 - b.x1 != w || b.y2 - b.y1 != h) {
        writer.close();
        unlink(input.c_str());
        return error("Source frames differ in size within the clip.");
      }
      const int sc = img->getPixelComponents() == OFX::ePixelComponentRGBA ? 4 : 3;
      // Black Out Outside ROI: the source times its own alpha matte, in the source's colour space
      // (black stays near black after the colour conversion).
      const bool blackOut = useRoi && roi.mask;
      for (int row = 0; row < ch; ++row) {
        const int srcRow = roi.box.y + row;
        const auto* p = static_cast<const float*>(img->getPixelAddress(b.x1 + roi.box.x, b.y2 - 1 - srcRow));
        for (int x = 0; x < cw; ++x)
          for (int k = 0; k < 3; ++k) rgb[size_t(x) * 3 + k] = p[size_t(x) * sc + k];
        if (useRoi && (blackOut || analyzer))
          roiRowAlpha(static_cast<const float*>(img->getPixelAddress(b.x1, b.y2 - 1 - srcRow)), sc, w,
                      maskRow.data());
        // Motion on the picture before Black Out, inside the ROI matte (75).
        if (analyzer) analyzer->addRow(row, rgb.data(), useRoi ? maskRow.data() + roi.box.x : nullptr);
        if (blackOut) {
          for (int x = 0; x < cw; ++x)
            for (int k = 0; k < 3; ++k) rgb[size_t(x) * 3 + k] *= maskRow[size_t(roi.box.x + x)];
        }
        floatToHalf(rgb.data(), frame.data() + size_t(row) * cw * 3, rgb.size());
      }
      if (analyzer) motion[f] = analyzer->endFrame();
      keys[f] = matteKey(hashImage(*img), sig);
      const std::vector<float> thumb = imageThumb(*img);
      thumbs.insert(thumbs.end(), thumb.begin(), thumb.end());
      if (!writer.writeFrame(frame.data(), err)) {
        writer.close();
        unlink(input.c_str());
        return error(err);
      }
    }
    writer.close();
    if (prep_) prep_->set(1.0, "Starting the job", true);
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    LOGI("process: staged %d frames in %.2f s (%.1f ms/frame), %.1f MB in %s", n, sec,
         1000.0 * sec / n, double(n) * cw * ch * 6 / 1048576.0, input.c_str());
    if (hold == 0) {
      chunks = planAutoChunks(autoHolds(motion), sizeIdx);
      std::vector<double> sorted(motion.begin() + 1, motion.end());
      std::sort(sorted.begin(), sorted.end());
      std::string plan;
      const int total = planModelFrames(chunks);
      for (const auto& c : chunks)
        plan += (plan.empty() ? "" : " ") + std::to_string(c.start) + "+" + std::to_string(c.len) + "@" +
                std::to_string(c.hold) + "x";
      LOGI("process: auto hold: motion px/frame median %.1f, max %.1f; %d chunk(s) %s; %d model frames "
           "for %d frames",
           sorted.empty() ? 0.0 : sorted[sorted.size() / 2], sorted.empty() ? 0.0 : sorted.back(),
           int(chunks.size()), plan.c_str(), total, n);
      std::string per;
      for (int f = 1; f < n; ++f) per += (f > 1 ? " " : "") + std::to_string(int(std::lround(motion[f])));
      LOGD("process: auto hold: motion per frame %s", per.c_str());
    }

    double seconds = 10.0;
    int sim = 0;
    simSeconds_->getValue(seconds);
    simulate_->getValue(sim);
    std::ostringstream js;
    js << "{\"job_id\":" << jsonStr(jobId) << ",\"node_id\":" << jsonStr(nodeId_)
       << ",\"input\":" << jsonStr(input) << ",\"width\":" << cw << ",\"height\":" << ch
       << ",\"full_width\":" << w << ",\"full_height\":" << h;
    if (useRoi)
      js << ",\"roi\":[" << roi.box.x << "," << roi.box.y << "," << roi.box.w << "," << roi.box.h << "]";
    js << ",\"merge\":" << (mergeMode == 1 ? "\"flow\"" : "\"smooth\"")
       << ",\"frames\":" << n << ",\"chunks\":[";
    for (size_t c = 0; c < chunks.size(); ++c)
      js << (c ? "," : "") << "[" << chunks[c].start << "," << chunks[c].len << "]";
    js << "],\"holds\":[";
    for (size_t c = 0; c < chunks.size(); ++c) js << (c ? "," : "") << chunks[c].hold;
    js << "],\"frame_keys\":[";
    for (int f = 0; f < n; ++f) js << (f ? "," : "") << jsonStr(keys[f]);
    js << "],\"contrib\":[";
    for (int f = 0; f < n; ++f) {
      js << (f ? "," : "") << "[";
      const auto contrib = frameContributions(chunks, f, overlap, mergeMode == 0);
      for (size_t c = 0; c < contrib.size(); ++c)
        js << (c ? "," : "") << "[" << contrib[c].chunk << "," << contrib[c].weight << "]";
      js << "]";
    }
    js << "],\"cache_root\":" << jsonStr(root)
       << ",\"worker\":"
       << jsonStr(resourcesDir() + (useDummy() ? "/worker/dummy_worker.py" : "/worker/ltx_worker.py"));
    // Input Colour: the mode and the colourspace the host delivered the frames in (worker:
    // colour.Converter). ocio_config stays "": the worker uses Flame's ACES 2.0 config, which has
    // the fixed view; the host's config is only logged.
    const std::string deliveredCs = deliveredColourspace();
    LOGI("process: Input Colour %s, Source delivered in '%s' (host OCIO config '%s')",
         kColourModeNames[colourMode()], deliveredCs.c_str(),
         getPropertySet().propGetString(kOfxImageEffectPropOCIOConfig, false).c_str());
    js << ",\"colour\":" << jsonStr(kColourModeNames[colourMode()]) << ",\"colour_tag\":" << jsonStr(deliveredCs);
    if (!useDummy()) {
      js << ",\"worker_python\":" << jsonStr(ltxPython) << ",\"worker_args\":[\"--model-dir\","
         << jsonStr(modelDir) << ",\"--embeddings\"," << jsonStr(root + "/prompt-empty.safetensors")
         << "],\"worker_socket\":" << jsonStr(workerSocket()) << ",\"model_dir\":" << jsonStr(modelDir)
         << ",\"ocio_config\":\"\",\"seed\":1234";
    }
    js << ",\"unload\":" << (runUnload ? "true" : "false");  // the run's, so the worker unloads after it
    js
       << ",\"seconds\":" << seconds << ",\"simulate\":" << jsonStr(kSimulations[sim])
       << ",\"precision\":" << jsonStr(effectivePrecision(prec)) << ",\"memory\":" << jsonStr(kMemoryTierKeys[int(tier)])
       << ",\"offload\":" << jsonStr(offloadArg(offload))
       << ",\"sim_vram_gb\":" << simVramGB() << ",\"sim_ram_gb\":" << simRamGB() << ",\"vram\":" << vramJson
       << ",\"flame_pid\":" << getpid()
       << ",\"title\":" << jsonStr("LTX Alpha Gen - " + std::to_string(n) + " frames") << "}";
    const std::string manifest = stagingDir() + "/ltxag_job_" + jobId + ".json";
    {
      std::ofstream mf(manifest);
      mf << js.str();
    }
    const std::string level = logLevel() == LogLevel::Debug ? "debug" : "info";
    // Before the launch: the render Flame triggers right after this button press must already
    // see PROCESSING (test 2: it raced job.py's own markers and showed NOT PROCESSED).
    // Decision 80: the run's matte index; its id goes into roiState (without one render uses the
    // exact key, as before 80, so a failed write only loses the tolerance).
    MatteIndex index;
    index.first = first, index.width = w, index.height = h, index.sig = sig, index.keys = keys;
    index.thumbs.swap(thumbs);
    std::string indexErr;
    if (writeMatteIndex(indexPath(root, jobId), index, indexErr))
      roi.run = jobId;
    else
      LOGW("process: matte index not written (%s): render will need the exact source", indexErr.c_str());
    setIfChanged(roiState_, formatRoiState(roi));  // render keys on it from now on
    setIfChanged(roiInfo_, useRoi ? "Crop " + std::to_string(roi.box.w) + "x" + std::to_string(roi.box.h)
                                  : std::string("None (alpha opaque)"));
    markPending(root, keys, getpid());
    const bool ok = launchDetached(
        {jobPython, "-I", "-B", resourcesDir() + "/worker/job.py", manifest},
        cleanEnvironment({"LTXAG_LOG_LEVEL=" + level}), err);
    if (!ok) {
      clearPending(root, keys);
      unlink(input.c_str());
      unlink(manifest.c_str());
      unlink(indexPath(root, jobId).c_str());
      return error("Could not start processing: " + err);
    }
    if (prep_) prep_->close();  // job.py's own progress window takes over
    {
      std::lock_guard<std::mutex> lock(jobMutex_);
      lastJobId_ = jobId;
    }
    setIfChanged(status_, "Processing " + std::to_string(n) + " frames");
    LOGI("process: job launched (job python %s, worker %s)", jobPython.c_str(),
         useDummy() ? "dummy" : ltxPython.c_str());
    startWatcher(jobId, root, keys);
  }

  // --- Decision 42 (a): follow the job and nudge Flame to re-render. EXPERIMENT. ---
  void startWatcher(const std::string& jobId, const std::string& root, const std::vector<std::string>& keys) {
    stopWatcher();
    bool enabled = true;
    autoRefresh_->getValue(enabled);
    if (!enabled) {
      LOGI("auto refresh off: no watcher");
      return;
    }
    stopFlag_ = false;
    const std::string node = nodeId_;
    watcher_ = std::thread([this, jobId, root, node, keys] { watch(jobId, root, node, keys); });
  }

  void stopWatcher() {
    stopFlag_ = true;
    if (watcher_.joinable()) watcher_.join();
  }

  // Setup runs as its own process; nothing tells the node when it is done, so the status stayed
  // "Models: NO" and the params disabled until the next user edit (Mac test 2026-10-13). This
  // thread polls the user config until Setup reports ready, then refreshes the Setup UI; changes
  // from a non-action thread show at the next interaction in Flame (see "Flame host behaviour").
  void startSetupWatcher() {
    stopSetupWatcher();
    setupStop_ = false;
    const std::string node = nodeId_;
    setupWatcher_ = std::thread([this, node] {
      LogScope scope(node);
      LOGI("setup watcher started (this thread is not an OFX action thread)");
      const auto t0 = std::chrono::steady_clock::now();
      while (!setupStop_ && std::chrono::steady_clock::now() - t0 < std::chrono::hours(4)) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        if (!setupState().ready()) continue;
        try {
          refreshSetupUi();
          LOGI("setup watcher: setup complete; Setup UI refreshed from a non-action thread");
        } catch (const std::exception& e) {
          LOGE("setup watcher: refresh FAILED: %s [%s]", e.what(), typeid(e).name());
        }
        return;
      }
      LOGI("setup watcher finished without a ready setup");
    });
  }

  void stopSetupWatcher() {
    setupStop_ = true;
    if (setupWatcher_.joinable()) setupWatcher_.join();
  }

  void watch(const std::string& jobId, const std::string& root, const std::string& node,
             const std::vector<std::string>& keys) {
    LogScope scope(node, jobId);
    LOGI("watcher started (this thread is not an OFX action thread)");
    std::string lastSeen;
    int tick = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (!stopFlag_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      const std::string j = readFile(root + "/jobs/" + jobId + ".json");
      if (j.empty()) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(60)) {
          // job.py never ran, so the markers written before the launch (with Flame's pid) would
          // otherwise show PROCESSING for as long as Flame runs.
          clearPending(root, keys);
          LOGW("watcher: job wrote no status within 60 s; cleared its pending markers, giving up");
          return;
        }
        continue;
      }
      const std::string state = jsonField(j, "state");
      const std::string seen = state + "/" + jsonField(j, "chunks_done");
      if (seen == lastSeen) continue;
      lastSeen = seen;
      std::string text;
      if (state == "running")
        text = "Processing: " + jsonField(j, "chunks_done") + "/" + jsonField(j, "chunks") +
               " chunks done";
      else if (state == "done")
        text = "Done: " + jsonField(j, "frames_done") + " frames";
      else if (state == "cancelled")
        text = "Cancelled";
      else
        text = "Failed: " + jsonField(j, "message").substr(0, 20);
      try {
        LOGI("watcher: %s -> status + refresh tick %d from a non-action thread", seen.c_str(),
             tick + 1);
        setIfChanged(status_, text);
        refreshTick_->setValue(++tick);
        LOGI("watcher: host accepted the param changes");
      } catch (const std::exception& e) {
        LOGE("watcher: param change FAILED: %s [%s]", e.what(), typeid(e).name());
        return;
      }
      if (state != "running") break;
    }
    LOGI("watcher finished");
  }

  void purgeNode() {
    const std::string root = cacheRoot();
    std::vector<std::string> keys;
    // Decision 80: with a run index, its keys (no source frames fetched: that took ~100 s on a
    // UHD clip). A copy sharing the run loses the mattes too (as before, for the same source).
    std::string v;
    roiState_->getValue(v);
    const std::string run = parseRoiState(v).run;
    MatteIndex index;
    if (!run.empty() && readMatteIndex(indexPath(root, run), index)) {
      keys = index.keys;
      unlink(indexPath(root, run).c_str());
      LOGI("purgeNode: run %s from its matte index", run.c_str());
    } else {
      const OfxRangeD r = src_->getFrameRange();
      const std::string sig = paramSignature();
      for (int t = int(std::lround(r.min)); t <= int(std::lround(r.max)); ++t) {
        std::unique_ptr<OFX::Image> img(src_->fetchImage(double(t)));
        if (img) keys.push_back(matteKey(hashImage(*img), sig));
      }
    }
    const size_t n = purgeKeys(root, keys);
    LOGI("purgeNode: %zu of %zu frames had cached mattes, removed", n, keys.size());
    setIfChanged(roiState_, "");  // back to never processed: pass-through (decision 71)
    setIfChanged(status_, "Cache purged: " + std::to_string(n) + " frames");
    refreshCacheInfo();
  }

  void saveAsDefault() {
    int prec = 0, mem = 0;
    double head = 0.0;
    bool unl = true;
    precision_->getValue(prec);
    headroom_->getValue(head);
    unload_->getValue(unl);
    memory_->getValue(mem);
    mem = std::min(std::max(mem, 0), kMemoryTiers - 1);
    UserConfig cfg = loadUserConfig();
    cfg["precision"] = kPrecisions[prec];
    cfg["headroom_gb"] = fmtGB(head);
    cfg["unload"] = unl ? "1" : "0";
    cfg["memory"] = kMemoryTierKeys[mem];  // decision 82
    const bool ok = saveUserConfig(cfg);
    LOGI("saveAsDefault: %s precision=%s headroom=%.1f unload=%d memory=%s", ok ? "ok" : "FAILED",
         kPrecisions[prec], head, int(unl), kMemoryTierKeys[mem]);
    sendMessage(OFX::Message::eMessageMessage, "",
                ok ? "Saved as your default for new LTX Alpha Gen nodes."
                   : "Could not write " + userConfigPath());
  }

  void download() {
    std::string token, dir, existing;
    token_->getValue(token);
    modelDir_->getValue(dir);
    existingDir_->getValue(existing);
    dir = trimSlashes(dir);
    existing = trimSlashes(existing);
    LOGI("download pressed: licence=%d token length=%zu model dir=%s existing=%s",
         int(setupState().licenceAccepted), token.size(), dir.c_str(), existing.c_str());
    if (!setupState().licenceAccepted)
      return error("Accept the LTX-2 Community License before downloading.");
    // The token is optional: everything may already be in the Model Folder or the Existing
    // Models folder (decision 51). The helper says which files still need it.
    std::string err;
    const std::string helper = resourcesDir() + "/helper/setup_helper.py";
    std::vector<std::string> argv = {pythonPath(), "-I", "-B", helper, "--model-dir", dir,
                                     "--cache-root", cacheRoot()};
    if (!existing.empty()) {
      argv.insert(argv.end(), {"--existing", existing});
      // Decision 66: link to the existing files instead of copying them. Asked each time; a host
      // that doesn't answer (neither Yes nor No) gets the copy, as before.
      const OFX::Message::MessageReplyEnum reply = sendMessage(
          OFX::Message::eMessageQuestion, "",
          "Link to the model files found in Existing Models instead of copying them?\n\n"
          "Yes: link (saves up to 73 GB). The Existing Models folder must then stay where it is "
          "and stay available; on a network folder every model load is slower.\n\n"
          "No: copy them into the Model Folder (independent of the original files).\n\n"
          "Either way each file is checked against its expected checksum first.");
      const bool link = reply == OFX::Message::eMessageReplyYes;
      LOGI("download: link instead of copy? reply %d -> %s", int(reply), link ? "link" : "copy");
      if (link) argv.push_back("--link");
    }
    const std::string level = logLevel() == LogLevel::Debug ? "debug" : "info";
    Env extras = {"LTXAG_LOG_LEVEL=" + level};
    if (!token.empty()) extras.push_back("HF_TOKEN=" + token);
    const bool ok = launchDetached(argv, cleanEnvironment(extras), err);
    token.assign(token.size(), '\0');
    token_->setValue("");  // decision 13: used once, then discarded
    // Decision 41: say what happened to the token instead of leaving a blank field.
    setIfChanged(tokenCaption_, ok && !token.empty() ? "Token used " + timeStr("%H:%M") + ", not stored"
                                                     : std::string(kTokenCaptionDefault));
    if (!ok) error("Download failed to start: " + err);
    LOGI("download: helper %s %s; token cleared", ok ? "launched" : "FAILED", err.c_str());
    if (ok) startSetupWatcher();
  }

  // Bundles logs, environment and job status files for a support request (decision 39).
  void collectLogs() {
    const std::string dir = logDir();
    {
      std::ofstream envf(dir + "/environment.txt");
      for (const auto& line : environmentSnapshot(hostInfo(), resourcesDir())) envf << line << "\n";
    }
    const std::string bundle =
        homeDir() + "/ltx-alphagen-support-" + timeStr("%Y%m%d-%H%M%S") + ".tar.gz";
    std::vector<std::string> argv = {"/usr/bin/tar", "-czf", bundle, "-C",
                                     dir.substr(0, dir.rfind('/')), "logs"};
    const std::string root = cacheRoot();
    struct stat st {};
    if (stat((root + "/jobs").c_str(), &st) == 0) {
      argv.insert(argv.end(), {"-C", root, "jobs"});
    }
    std::string err;
    WorkerProcess tar;
    std::vector<std::string> lines;
    const bool started = tar.start(argv, cleanEnvironment(), err);
    if (started)
      while (tar.readLines(200, lines)) {
      }
    const int status = started ? tar.wait() : -1;
    const bool ok = started && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    for (const auto& l : lines) LOGW("collectLogs: tar: %s", l.c_str());
    LOGI("collectLogs: %s -> %s %s", ok ? "ok" : "FAILED", bundle.c_str(), err.c_str());
    sendMessage(ok ? OFX::Message::eMessageMessage : OFX::Message::eMessageError, "",
                ok ? "Support bundle written to " + bundle +
                         ". Please review it before sending: it contains your logs, system "
                         "details and folder paths, but no images and no token."
                   : "Could not write the support bundle: " + err);
  }

  OFX::Clip* src_;
  OFX::Clip* dst_;
  OFX::ChoiceParam* chunkSize_;
  OFX::ChoiceParam* frameHold_;
  OFX::ChoiceParam* memory_;
  OFX::ChoiceParam* legacyOffload_;
  OFX::ChoiceParam* merge_;
  OFX::IntParam* roiMargin_;
  OFX::BooleanParam* roiMask_;
  OFX::BooleanParam* roiLimit_;
  OFX::StringParam* roiState_;
  OFX::StringParam* roiInfo_;
  OFX::ChoiceParam* colourMode_;
  OFX::ChoiceParam* legacyColour_;
  OFX::StringParam* status_;
  OFX::BooleanParam* showMarker_;
  OFX::ChoiceParam* precision_;
  OFX::BooleanParam* unload_;
  OFX::DoubleParam* headroom_;
  OFX::BooleanParam* accept_;
  OFX::StringParam* tokenCaption_;
  OFX::StringParam* token_;
  OFX::StringParam* modelDir_;
  OFX::StringParam* existingDir_;
  OFX::StringParam* setupStatus_;
  OFX::BooleanParam* debugLog_;
  OFX::StringParam* cacheDir_;
  OFX::StringParam* cacheInfo_;
  OFX::DoubleParam* simSeconds_;
  OFX::ChoiceParam* simulate_;
  OFX::DoubleParam* simNeed_;
  OFX::StringParam* python_;
  OFX::BooleanParam* enforceGate_;
  OFX::BooleanParam* autoRefresh_;
  OFX::BooleanParam* useDummy_;
  OFX::BooleanParam* initialized_;
  OFX::StringParam* nodeIdParam_;
  OFX::IntParam* refreshTick_;
  std::string nodeId_;
  std::mutex jobMutex_;
  std::string lastJobId_;
  PrepStatus* prep_ = nullptr;  // the preparing window while process() runs (79)
  bool inChangedParam_ = false;
  bool loggedOutput_ = false;
  bool loggedDeliveredCs_ = false;
  std::string lastOutputCs_;
  std::string lastDeliveredCs_;  // render logs the delivered colourspace when it changes
  std::thread watcher_;
  std::thread setupWatcher_;
  std::atomic<bool> setupStop_{false};
  bool gateWasClosed_ = false;  // render: refresh the Setup UI once Setup has completed
  std::unique_ptr<MatteIndex> index_;  // runIndex(): the loaded index of indexPath_ (80)
  std::string indexPath_;
  std::string changedLoggedRun_;  // the index whose changed source was logged at WARN
  std::atomic<bool> stopFlag_{false};
};

template <class D>
D* labelled(D* p, const char* label, const char* hint) {
  p->setLabels(label, label, label);
  if (hint && *hint) p->setHint(hint);
  return p;
}

class AlphaGenFactory : public OFX::PluginFactoryHelper<AlphaGenFactory> {
 public:
  AlphaGenFactory()
      : PluginFactoryHelper<AlphaGenFactory>(kPluginId, LTXAG_VERSION_MAJOR, LTXAG_VERSION_MINOR) {}

  // Input Colour Auto: after the Support library's GetClipPreferences, the OpenFX 1.5 colour
  // request on the out args (the 1.4 Support library has no such call; as Matte Refine ML).
  static OfxStatus entry(const char* action, const void* handle, OfxPropertySetHandle in,
                         OfxPropertySetHandle out) {
    if (std::strcmp(action, kOfxImageEffectActionGetOutputColourspace) == 0) {
      try {
        auto* fx = dynamic_cast<AlphaGenEffect*>(
            OFX::Private::retrieveImageEffectPointer((OfxImageEffectHandle)handle));
        const std::string cs = fx ? fx->outputColourspace() : "";
        if (cs.empty()) return kOfxStatReplyDefault;
        OFX::PropertySet(out).propSetString(kOfxImageClipPropColourspace, cs);
        return kOfxStatOK;
      } catch (const std::exception& e) {
        LOGE("colour: GetOutputColourspace FAILED: %s", e.what());
        return kOfxStatFailed;
      }
    }
    const OfxStatus st = FactoryMainEntryHelper<AlphaGenFactory>::mainEntry(action, handle, in, out);
    if (std::strcmp(action, kOfxImageEffectActionGetClipPreferences) != 0) return st;
    if (st != kOfxStatOK && st != kOfxStatReplyDefault) return st;
    try {
      auto* fx = dynamic_cast<AlphaGenEffect*>(
          OFX::Private::retrieveImageEffectPointer((OfxImageEffectHandle)handle));
      return fx ? fx->requestColour(out, st) : st;
    } catch (const std::exception& e) {
      LOGE("colour: clip preferences FAILED: %s", e.what());
      return st;
    }
  }
  OfxPluginEntryPoint* getMainEntry() override { return entry; }

  void describe(OFX::ImageEffectDescriptor& desc) override {
    logConfigure();
    rotateLogs();
    LOGI("==== plugin load (describe) ====");
    for (const auto& line : environmentSnapshot(hostInfo(), resourcesDir()))
      LOGI("env %s", line.c_str());
    const size_t staged = sweepStaleStaging();
    const SweepResult sw = sweepCache(cacheSettings(loadUserConfig()));
    LOGI("sweep: %zu stale staging file(s); cache aged %zu, capped %zu, kept %zu (%.1f MB), "
         "freed %.1f MB; run indexes aged %zu",
         staged, sw.aged, sw.capped, sw.kept, sw.bytesKept / 1048576.0, sw.bytesFreed / 1048576.0,
         sw.indexesAged);
    desc.setLabels(kPluginLabel, kPluginLabel, kPluginLabel);
    desc.setPluginGrouping("LTX");
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.setSingleInstance(false);
    desc.setHostFrameThreading(false);
    desc.setSupportsMultiResolution(false);
    desc.setSupportsTiles(false);
    desc.setTemporalClipAccess(true);
    desc.setRenderTwiceAlways(false);
    desc.setSupportsMultipleClipPARs(false);
    desc.setRenderThreadSafety(OFX::eRenderInstanceSafe);
    // Input Colour Auto: OpenFX 1.5 colour management (ofxColour.h), as Matte Refine ML declares
    // it; a host without it ignores these, and the source arrives unconverted (no tag).
    desc.getPropertySet().propSetString(kOfxImageEffectPropColourManagementStyle,
                                        kOfxImageEffectColourManagementOCIO, false);
    desc.getPropertySet().propSetString(kOfxImageEffectPropColourManagementAvailableConfigs,
                                        "ofx-native-v1.5_aces-v1.3_ocio-v2.3", false);
  }

  void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) override {
    try {
      describeParams(desc);
      LOGI("describeInContext ctx=%d done", int(ctx));
    } catch (const std::exception& e) {
      LOGE("describeInContext ctx=%d FAILED: %s [%s]", int(ctx), e.what(), typeid(e).name());
      throw;
    }
  }

  void describeParams(OFX::ImageEffectDescriptor& desc) {
    const Defaults d = computeDefaults();
    LOGI("describeInContext: defaults [%s]", d.source.c_str());

    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->addSupportedComponent(OFX::ePixelComponentRGB);
    src->setTemporalClipAccess(true);
    src->setSupportsTiles(false);
    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentAlpha);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->setSupportsTiles(false);
    // Flame (test 2/3 screenshots): params flow into columns of <= 5 rows, 6 columns per
    // tab; each group starts a column; tabs are named after OFX pages in order. Earlier
    // builds listed every param as a page child and Flame ignored page membership. Here
    // pages list ONLY their groups (allowed by the OFX spec) — Flame still ignored that
    // (2026-10-10). Groups are defined in tab order; tabs come only from overflow, hence the
    // spacer columns below (decision 52).
    OFX::PageParamDescriptor* main = desc.definePageParam("Alpha Gen");
    OFX::PageParamDescriptor* setupPage = desc.definePageParam("Setup");
    OFX::PageParamDescriptor* proto = LTXAG_DEV_BUILD ? desc.definePageParam("Prototype") : nullptr;
    auto group = [&](const char* name, const char* text, OFX::PageParamDescriptor* page) {
      auto* g = desc.defineGroupParam(name);
      g->setLabels(text, text, text);
      g->setOpen(true);
      if (page) page->addChild(*g);
      return g;
    };
    auto place = [](OFX::ParamDescriptor& p, OFX::GroupParamDescriptor* g) { p.setParent(*g); };
    auto label = [&](const char* name, const char* text, const char* def) {
      auto* p = labelled(desc.defineStringParam(name), text, "");
      p->setStringType(OFX::eStringTypeLabel);
      p->setDefault(def);
      p->setIsPersistant(false);
      p->setEvaluateOnChange(false);
      return p;
    };
    auto button = [&](const char* name, const char* text, const char* hint) {
      return labelled(desc.definePushButtonParam(name), text, hint);
    };
    auto perUser = [](OFX::ValueParamDescriptor* p) {
      p->setIsPersistant(false);
      p->setEvaluateOnChange(false);
      p->setAnimates(false);
    };

    // --- Alpha Gen (5 rows) ---
    auto* gMain = group("grpMain", "Alpha Gen", main);
    auto* colour = labelled(desc.defineChoiceParam(kPColourMode), "Input Colour",
                            "Auto: Flame converts the source to ACEScg using the clip's colour "
                            "tag, then the model sees it through the ACES 2.0 SDR 100 nits (Rec.709) "
                            "view; Rec.709 video is used as it is. The image output then shows the "
                            "picture with the matte overlay in display space. Bypass: no conversion "
                            "(the source is already display-referred); the image output shows the "
                            "matte too.");
    for (const char* c : kColourModeNames) colour->appendOption(c);
    // Bypass, so setups saved before this param existed load as Bypass (the old default); new
    // nodes are set to Auto in createInstance.
    colour->setDefault(kColourBypass);
    desc.addClipPreferencesSlaveParam(*colour);  // a change re-runs GetClipPreferences
    place(*colour, gMain);
    place(*button(kPProcess, "Process",
                  "Generate mattes for the whole clip in the background. Progress and Cancel "
                  "appear in a separate window."),
          gMain);
    place(*label(kPStatus, "Status", "Not processed"), gMain);
    auto* marker = labelled(desc.defineBooleanParam(kPShowMarker), "Show Marker",
                            "Draw a faint marker (PROCESSING, NOT CONNECTED) on frames without a "
                            "matte. Off: such frames are plain black. A missing matte on a "
                            "processed node always shows MATTE MISSING.");
    marker->setDefault(true);
    place(*marker, gMain);

    // --- GPU Memory (5 rows: 2 + 2 + 1; decision 82) ---
    // Memory before Precision: Balanced / Low Memory fix Precision at fp8.
    auto* gGpu = group("grpGpu", "GPU Memory", main);
    // Decision 82 (ofx/MEMORY.md): index stored; default Auto. Labels name the GPU each tier suits.
    auto* mem = labelled(desc.defineChoiceParam(kPMemory), "Memory",
                         kMps ? "Memory tiers are for NVIDIA GPUs; on this Mac the model always runs on the GPU."
                              : "How the model uses GPU memory. Auto: picks Fast, Balanced or Low Memory "
                                "at Process from the free GPU memory, this computer's RAM and the clip "
                                "size (the log says which and why). Fast: the whole model on the GPU, "
                                "your Precision. Balanced: fp8, the model's weights stay in this "
                                "computer's RAM (about 27 GB, 34 GB while loading) and stream to the GPU; "
                                "large chunks, nearly as fast. Low Memory: as Balanced, for 8-16 GB cards: "
                                "short chunks, and the weights leave the GPU while a chunk is decoded "
                                "if the decode needs the room. Balanced and Low Memory set Precision to fp8.");
    for (const char* o : kMemoryTierNames) mem->appendOption(o);
    mem->setDefault(int(MemoryTier::Auto));
    mem->setEvaluateOnChange(false);
    place(*mem, gGpu);
    auto* prec = labelled(desc.defineChoiceParam(kPPrecision), "Precision",
                          "bf16: reference quality. fp8: about half the GPU memory.");
    for (const char* p : kPrecisions) prec->appendOption(p);
    prec->setDefault(d.precision);
    place(*prec, gGpu);
    auto* unload = labelled(desc.defineBooleanParam(kPUnload), "Unload GPU",
                            "Return all GPU memory to Flame when this node's processing ends. Turn "
                            "off on all but the last Alpha Gen node to reuse the loaded model.");
    unload->setDefault(d.unload);
    place(*unload, gGpu);

    // --- Chunking (4 rows; decisions 61, 62) ---
    auto* gChunk = group("grpChunk", "Chunking", main);
    auto* csize = labelled(desc.defineChoiceParam(kPChunkSize), "Chunk Size",
                           "Frames per model run. Auto: the longest that fits the free GPU memory. "
                           "Smaller chunks need less memory but have more seams, and the model may "
                           "pick a different main object in each chunk.");
    for (const char* c : kChunkSizeNames) csize->appendOption(c);
    csize->setDefault(0);
    csize->setEvaluateOnChange(false);
    place(*csize, gChunk);
    auto* merge = labelled(desc.defineChoiceParam(kPMerge), "Merge",
                           "How overlapping chunks are joined. Smooth: an eased dissolve. Flow Warp: "
                           "the two mattes are warped towards each other first, so edges move instead "
                           "of ghosting (a few seconds per seam).");
    for (const char* c : kMergeNames) merge->appendOption(c);
    merge->setDefault(0);
    merge->setEvaluateOnChange(false);
    place(*merge, gChunk);

    // --- Motion (2 rows; decisions 52, 74): the 6th column of tab 1 (Alpha Gen, GPU Memory,
    // Chunking, Motion, ROI, Cache), so the Setup page's groups overflow to tab 2, which Flame
    // names after the next page ("Setup").
    auto* gMotion = group("grpMotion", "Motion", main);
    auto* hold = labelled(desc.defineChoiceParam(kPFrameHold), "Frame Hold",
                          "For fast motion. The model packs 8 frames into one step, so motion "
                          "within 8 frames can blur the matte. 2x/4x/8x repeat each frame so a "
                          "step holds 4/2/1 source frames; processing takes about 2/4/8 times as long. "
                          "Auto measures the motion (inside the ROI alpha, if any) and holds only "
                          "the chunks that need it.");
    for (const char* c : kFrameHoldNames) hold->appendOption(c);
    hold->setDefault(0);
    place(*hold, gMotion);

    // --- ROI (4 rows; decision 63): the matte is the picture's own alpha ---
    auto* gRoi = group("grpRoi", "ROI (Alpha)", main);
    place(*label(kPRoiInfo, "ROI", "Alpha = ROI"), gRoi);
    auto* rmargin = labelled(desc.defineIntParam(kPRoiMargin), "ROI Margin (px)",
                             "Pixels of context added around the matte's bounding box over the whole "
                             "clip (at least 32). The crop is also at least 512 pixels per side and a "
                             "multiple of 32.");
    rmargin->setRange(kRoiMinMargin, 2048);
    rmargin->setDisplayRange(kRoiMinMargin, 256);
    rmargin->setDefault(64);
    place(*rmargin, gRoi);
    auto* rmask = labelled(desc.defineBooleanParam(kPRoiMask), "Black Out Outside ROI",
                           "Black out everything outside the alpha matte before inference, a stronger "
                           "cue than the crop alone. Dilate the matte upstream if it is tight.");
    rmask->setDefault(false);
    place(*rmask, gRoi);
    auto* rlimit = labelled(desc.defineBooleanParam(kPRoiLimit), "Multiply Result by ROI",
                            "Multiply the result by the ROI matte (applied when viewing, no "
                            "reprocessing needed).");
    rlimit->setDefault(false);
    place(*rlimit, gRoi);

    // --- Cache (5 rows) ---
    auto* gCache = group("grpCache", "Cache", main);
    auto* cdir = labelled(desc.defineStringParam(kPCacheDir), "Cache Folder",
                          "Where generated mattes are cached (about 4 MB per HD frame).");
    cdir->setStringType(OFX::eStringTypeDirectoryPath);
    cdir->setDefault(homeDir() + "/.cache/ltx-alphagen/mattes");
    perUser(cdir);
    place(*cdir, gCache);
    place(*label(kPCacheInfo, "Cache Size", ""), gCache);
    place(*button(kPPurgeNode, "Purge Cache", "Delete the cached mattes of this node's clip."),
          gCache);
    place(*button(kPPurgeAll, "Purge All", "Delete every cached matte of every node and project."),
          gCache);

    // --- Advanced (3 rows): the first column of tab 2. VRAM Reserve and Save Default stay per
    // node / per user as before; the Version label shows which build is loaded (Flame tests).
    auto* gAdv = group("grpAdvanced", "Advanced", setupPage);
    auto* head = labelled(desc.defineDoubleParam(kPHeadroom), "VRAM Reserve",
                          "GPU memory (GB) kept free for Flame while processing.");
    head->setRange(0.0, 256.0);
    head->setDisplayRange(0.0, 32.0);
    head->setDefault(d.headroomGB);
    place(*head, gAdv);
    place(*button(kPSaveDefault, "Save Default",
                  "Use this node's Memory, Precision, Unload GPU and VRAM Reserve for every new "
                  "LTX Alpha Gen node."),
          gAdv);
    place(*label("version", "Version", LTXAG_VERSION " (" LTXAG_GIT ")"), gAdv);

    // --- Licence (5 rows, per user) ---
    auto* gLic = group("grpLicence", "Licence", setupPage);
    place(*button(kPViewLicence, "View Licence", "Show the LTX-2.x Community License terms."),
          gLic);
    auto* accept = labelled(desc.defineBooleanParam(kPAccept), "I Accept",
                            "I accept the LTX-2.x Community License. Free below USD 10M annual "
                            "revenue; above that a paid Lightricks licence is required.");
    accept->setDefault(false);
    perUser(accept);
    place(*accept, gLic);
    place(*label(kPTokenCaption, "Token", kTokenCaptionDefault), gLic);
    auto* token = labelled(desc.defineStringParam(kPToken), "HF Token",
                           "Your Hugging Face access token (hf_...). Used for this download only, "
                           "never stored.");
    token->setDefault("");
    perUser(token);
    place(*token, gLic);
    place(*button(kPDownload, "Download",
                  "Install the LTX runtime and the models into the Model Folder: reuses verified "
                  "files from Existing Models, downloads the rest with your token."),
          gLic);

    // --- Models (5 rows, per user) ---
    auto* gModels = group("grpModels", "Models", setupPage);
    auto* dir = labelled(desc.defineStringParam(kPModelDir), "Model Folder",
                         "Where the models and the LTX runtime are installed (about 80 GB).");
    dir->setStringType(OFX::eStringTypeDirectoryPath);
    dir->setDefault(homeDir() + "/ltx-alphagen-models");
    perUser(dir);
    place(*dir, gModels);
    auto* ex = labelled(desc.defineStringParam(kPExistingDir), "Existing Models",
                        "Optional: a folder that may already contain the model files (e.g. a ComfyUI "
                        "models folder). Matching files are verified and copied instead of downloaded.");
    ex->setStringType(OFX::eStringTypeDirectoryPath);
    ex->setDefault("");
    perUser(ex);
    place(*ex, gModels);
    place(*label(kPSetupStatus, "Setup", ""), gModels);

    // --- Support (2 rows, per user) ---
    auto* gSupport = group("grpSupport", "Support", setupPage);
    auto* dbg = labelled(desc.defineBooleanParam(kPDebugLog), "Debug Logging",
                         "Verbose logging for troubleshooting (per user).");
    dbg->setDefault(false);
    perUser(dbg);
    place(*dbg, gSupport);
    place(*button(kPCollectLogs, "Collect Logs",
                  "Write a support bundle (logs and system details) to your home folder."),
          gSupport);

    // --- Prototype (dev builds; hidden otherwise) ---
    OFX::GroupParamDescriptor* gProto = proto ? group("grpProto", "Prototype", proto) : nullptr;
    auto* secs = labelled(desc.defineDoubleParam(kPSimSeconds), "Sim Seconds",
                          "Simulated processing time per chunk.");
    secs->setRange(0.0, 3600.0);
    secs->setDisplayRange(0.0, 120.0);
    secs->setDefault(20.0);
    auto* sim = labelled(desc.defineChoiceParam(kPSimulate), "Simulate",
                         "Make the next Process run fail on purpose.");
    for (const char* s : kSimulations) sim->appendOption(s);
    sim->setDefault(0);
    auto* needp = labelled(desc.defineDoubleParam(kPSimNeed), "Sim VRAM GB",
                           "Pretend the run needs this much GPU memory (0 = skip the check).");
    needp->setRange(0.0, 1024.0);
    needp->setDisplayRange(0.0, 128.0);
    needp->setDefault(0.0);
    auto* py = labelled(desc.defineStringParam(kPPython), "Worker Python",
                        "Python used for the worker and helpers.");
    py->setStringType(OFX::eStringTypeFilePath);
    py->setDefault("/usr/bin/python3");
    auto* gate = labelled(desc.defineBooleanParam(kPEnforceGate), "Enforce Gate",
                          "Apply the licence/model gate as a release build would.");
    gate->setDefault(false);
    auto* refresh = labelled(desc.defineBooleanParam(kPAutoRefresh), "Auto Refresh",
                             "EXPERIMENT: refresh the viewer when processing finishes (sets a "
                             "param from a background thread).");
    refresh->setDefault(true);
    auto* dummy = labelled(desc.defineBooleanParam(kPUseDummy), "Use Dummy",
                           "Use the dummy worker (luminance, no GPU) instead of the real model. "
                           "Sim Seconds and Simulate only apply to the dummy.");
    dummy->setDefault(false);
    for (OFX::ValueParamDescriptor* p :
         std::vector<OFX::ValueParamDescriptor*>{secs, sim, needp, py, gate, refresh, dummy}) {
      p->setEvaluateOnChange(false);
      if (gProto)
        place(*p, gProto);
      else
        p->setIsSecret(true);
    }

    // --- Hidden ---
    auto* legacy = desc.defineChoiceParam(kPColour);  // the old Input Colour (saved setups load)
    for (const char* c : kLegacyColourSpaces) legacy->appendOption(c);
    legacy->setDefault(0);
    legacy->setIsSecret(true);
    legacy->setEvaluateOnChange(false);
    auto* legacyOff = desc.defineChoiceParam(kPOffload);  // the unreleased Offload (82; saved setups load)
    for (const char* o : kOffloadNames) legacyOff->appendOption(o);
    legacyOff->setDefault(0);
    legacyOff->setIsSecret(true);
    legacyOff->setEvaluateOnChange(false);
    auto* roist = desc.defineStringParam(kPRoiState);
    roist->setDefault("");
    roist->setIsSecret(true);
    roist->setEvaluateOnChange(false);
    auto* init = desc.defineBooleanParam(kPInitialized);
    init->setDefault(false);
    init->setIsSecret(true);
    init->setEvaluateOnChange(false);
    auto* nid = desc.defineStringParam(kPNodeId);
    nid->setDefault("");
    nid->setIsSecret(true);
    nid->setEvaluateOnChange(false);
    auto* tick = desc.defineIntParam(kPRefreshTick);
    tick->setDefault(0);
    tick->setIsSecret(true);
    tick->setIsPersistant(false);
    tick->setCanUndo(false);
    tick->setEvaluateOnChange(true);  // the point: a change makes Flame re-render
  }

  OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
    return new AlphaGenEffect(handle);
  }
};

}  // namespace

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
  static AlphaGenFactory factory;
  ids.push_back(&factory);
}
}  // namespace Plugin
}  // namespace OFX
