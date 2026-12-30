// ltxag-run: the headless command-line front end of LTX Alpha Gen (cli/CLAUDE.md).
// Plans a run with the plugin's own code (run_plan.h: Memory tier, Auto chunk size from the estimate and the
// live free GPU memory, ROI, Black Out, Auto hold, Merge), stages the frames and a manifest exactly as the
// plugin's Process does, runs worker/job.py in the foreground (--no-ui --events) and exports the mattes.
// Where the plugin would ask Yes/No it refuses (exit 3). Linux first (Rocky 9); builds on macOS too.

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "cache.h"
#include "chunk_plan.h"
#include "half.h"
#include "log.h"
#include "motion.h"
#include "offload.h"
#include "platform.h"
#include "process.h"
#include "roi.h"
#include "run_plan.h"
#include "sha256.h"
#include "transport.h"
#include "user_config.h"

#ifndef LTXAG_VERSION
#define LTXAG_VERSION "0.0.0"
#endif
#ifndef LTXAG_GIT
#define LTXAG_GIT "unknown"
#endif
#ifndef LTXAG_DEV_BUILD
#define LTXAG_DEV_BUILD 0
#endif

using namespace ltxag;

namespace {

constexpr int kExitDone = 0, kExitFailed = 1, kExitUsage = 2, kExitRefused = 3, kExitExists = 4,
              kExitCancelled = 143;
constexpr int kMaxLongSide = 6000;  // decision 72, as plugin.cpp
#if defined(__APPLE__)
constexpr bool kMps = true;
#else
constexpr bool kMps = false;
#endif

volatile sig_atomic_t gStop = 0;
void onSignal(int sig) { gStop = sig; }

const char* const kHelp =
    "Usage: ltxag-run --state-dir DIR --in FILE.ltxa --out DIR --name PREFIX [options]\n"
    "       ltxag-run --estimate --width W --height H --frames N [options]\n"
    "       ltxag-run --help | --version\n"
    "\n"
    "Headless LTX Alpha Gen: the same mattes as the OFX plugin's Process for the same settings.\n"
    "Progress lines go to stdout (\"ltxag ...\"), human text to stderr; the last stdout line is the JSON\n"
    "record of the run (also written to --result FILE).\n"
    "\n"
    "Input and output:\n"
    "  --in FILE          LTXA file: header <4sIIIII> (b\"LTXA\", version 1, W, H, N, C), then N*H*W*C\n"
    "                     float16, rows top-down; C = 3 (RGB) or 4 (RGBA: alpha = the ROI source,\n"
    "                     as the plugin's Matte input)\n"
    "  --first N          plate frame number of frame 0 (default 1; frames are contiguous)\n"
    "  --out DIR          output folder (created if missing)\n"
    "  --name PREFIX      outputs are PREFIX.%04d.<ext>, numbered by plate frame\n"
    "  --format F         matte (default; LTXM header + H*W float16, .matte), png16 (16-bit grey .png),\n"
    "                     exr (half float, channel A, uncompressed scanlines, .exr). Full plate size.\n"
    "  --overwrite        replace existing outputs (else exit 4 before anything runs)\n"
    "  --result FILE      also write the JSON record here\n"
    "\n"
    "Settings (defaults as a new plugin node; the config's saved defaults apply):\n"
    "  --colour auto|bypass       Input Colour (default auto)\n"
    "  --colour-tag NAME          with auto: the colourspace the frames are in (default ACEScg)\n"
    "  --precision bf16|fp8       default: bf16 if a full HD chunk fits the GPU, else fp8 (config: precision)\n"
    "  --memory auto|fast|balanced|low   Memory tier (default auto; balanced and low run fp8)\n"
    "  --chunk auto|full|half|quarter    Chunk Size (default auto: the longest that fits)\n"
    "  --merge smooth|flow        Merge of overlapping chunks (default smooth)\n"
    "  --hold auto|1|2|4|8        Frame Hold (default auto; 1 = off)\n"
    "  --reverse                  Reverse: the model sees the frames last to first (outputs keep their\n"
    "                             plate numbers; chunks in the record are in that order)\n"
    "  --roi alpha|X,Y,W,H|none   ROI: from the input's alpha (default), a box (top-down pixels, grown\n"
    "                             like the alpha's bounds), or the whole frame\n"
    "  --roi-margin N             pixels around the ROI (default 64, at least 32)\n"
    "  --roi-follow               Follow Subject (with --roi alpha): a crop that moves with the alpha,\n"
    "                             sized for the largest frame; frames with an empty alpha are not\n"
    "                             processed (black); Chunk Size auto takes quarter; an empty chunk is\n"
    "                             retried once at half length (config follow_retry=0: off)\n"
    "  --black-out                Black Out Outside ROI (needs an RGBA input)\n"
    "  --limit                    Multiply Result by ROI: the matte x the input's alpha (needs RGBA)\n"
    "  --seed N                   default 1234\n"
    "\n"
    "Setup and paths (every path comes from these flags, --config or --state-dir; nothing is read or\n"
    "written under $HOME: child processes get HOME and their caches inside the state folder):\n"
    "  --state-dir DIR    required for a run, absolute: logs, staging, temporary cache and the CLI's own\n"
    "                     resident worker live here (one run at a time per folder)\n"
    "  --config FILE      the plugin's config.conf format (model_dir, ltx_python, licence, defaults)\n"
    "  --model-dir DIR    overrides model_dir\n"
    "  --ltx-python FILE  overrides ltx_python (the LTX runtime's python)\n"
    "  --embeddings FILE  the prompt cache prompt-empty.safetensors (default: <cache_dir> from the\n"
    "                     config; required otherwise)\n"
    "  --ocio-config FILE OCIO config for Input Colour auto (default: $OCIO, else Flame's newest ACES 2.0\n"
    "                     config under /opt/Autodesk, as the plugin's worker)\n"
    "  --job-python FILE  python for job.py and the export, needs numpy (default as the plugin:\n"
    "                     /usr/bin/python3 on Linux, ltx_python on macOS)\n"
    "\n"
    "Estimate (no model load, no state written):\n"
    "  --estimate --width W --height H --frames N [--precision --chunk --memory --hold --roi X,Y,W,H]\n"
    "                     prints {\"plan\", \"need_gb\", \"available_gb\", \"fits\", \"ram_need_gb\"}\n"
    "\n"
    "Testing:\n"
    "  --dummy            the dummy worker (no model: a luminance \"matte\"); no setup needed\n"
    "  --dummy-seconds S  its time per chunk (default 10)\n"
    "  --dummy-simulate none|oom|crash|hang\n"
    "\n"
    "Progress lines: ltxag plan chunks=<n> frames=<N> roi=<x,y,w,h|follow:WxH|none>; ltxag stage <i> <name>;\n"
    "  ltxag step <i> <k> <n>; ltxag chunk_done <i> <done>/<N>; ltxag progress <0..1> <eta_s|-1>;\n"
    "  ltxag error <kind> <text>\n"
    "Exit codes: 0 done, 1 failed, 2 usage or bad input, 3 refused (memory, size, or where the plugin\n"
    "  would ask a question), 4 output exists, 143 cancelled (SIGTERM/SIGINT)\n";

struct Options {
  bool help = false, version = false, estimate = false;
  std::string stateDir, config, in, out, name, format = "matte", result;
  int first = 1;
  bool overwrite = false;
  std::string colour = "auto", colourTag = "ACEScg", precision, memory, chunk = "auto", merge = "smooth",
              hold = "auto", roi = "alpha";
  int roiMargin = 64;
  bool blackOut = false, limit = false;
  bool reverse = false;  // decision 84
  bool roiFollow = false;  // decision 87
  int seed = 1234;
  std::string modelDir, ltxPython, embeddings, jobPython, ocioConfig;
  int width = 0, height = 0, frames = 0;
  bool dummy = false;
  double dummySeconds = 10.0;
  std::string dummySimulate = "none";
};

bool toInt(const std::string& s, int& v) {
  char* e = nullptr;
  errno = 0;
  const long l = std::strtol(s.c_str(), &e, 10);
  if (s.empty() || *e || errno || l < INT_MIN || l > INT_MAX) return false;
  v = int(l);
  return true;
}

bool oneOf(const std::string& v, std::initializer_list<const char*> allowed) {
  for (const char* a : allowed)
    if (v == a) return true;
  return false;
}

// Relative paths are taken against the folder the CLI was started in, once; children get absolute ones.
bool absolutize(std::string& p, const char* what, std::string& err) {
  if (p.empty() || p[0] == '/') return true;
  char cwd[PATH_MAX];
  if (!getcwd(cwd, sizeof cwd)) return err = std::string(what) + ": cannot resolve the relative path " + p, false;
  p = std::string(cwd) + "/" + p;
  return true;
}

bool parseArgs(int argc, char** argv, Options& o, std::string& err) {
  std::vector<std::string> a(argv + 1, argv + argc);
  for (size_t i = 0; i < a.size(); ++i) {
    std::string k = a[i], v;
    bool hasEq = false;
    const auto eq = k.find('=');
    if (k.rfind("--", 0) == 0 && eq != std::string::npos) v = k.substr(eq + 1), k = k.substr(0, eq), hasEq = true;
    auto flag = [&](bool& b) {
      if (hasEq) return err = k + " takes no value", false;
      return b = true, true;
    };
    auto val = [&](std::string& s) {
      if (!hasEq) {
        if (i + 1 >= a.size()) return err = k + " needs a value", false;
        v = a[++i];
      }
      return s = v, true;
    };
    auto num = [&](int& n) {
      std::string s;
      if (!val(s)) return false;
      if (!toInt(s, n)) return err = k + ": not a whole number: " + s, false;
      return true;
    };
    bool ok = true;
    std::string s;
    if (k == "--help" || k == "-h") ok = flag(o.help);
    else if (k == "--version") ok = flag(o.version);
    else if (k == "--estimate") ok = flag(o.estimate);
    else if (k == "--overwrite") ok = flag(o.overwrite);
    else if (k == "--black-out") ok = flag(o.blackOut);
    else if (k == "--limit") ok = flag(o.limit);
    else if (k == "--reverse") ok = flag(o.reverse);
    else if (k == "--roi-follow") ok = flag(o.roiFollow);
    else if (k == "--dummy") ok = flag(o.dummy);
    else if (k == "--state-dir") ok = val(o.stateDir);
    else if (k == "--config") ok = val(o.config);
    else if (k == "--in") ok = val(o.in);
    else if (k == "--out") ok = val(o.out);
    else if (k == "--name") ok = val(o.name);
    else if (k == "--result") ok = val(o.result);
    else if (k == "--model-dir") ok = val(o.modelDir);
    else if (k == "--ltx-python") ok = val(o.ltxPython);
    else if (k == "--embeddings") ok = val(o.embeddings);
    else if (k == "--job-python") ok = val(o.jobPython);
    else if (k == "--ocio-config") ok = val(o.ocioConfig);
    else if (k == "--colour-tag") ok = val(o.colourTag);
    else if (k == "--first") ok = num(o.first);
    else if (k == "--roi-margin") ok = num(o.roiMargin);
    else if (k == "--seed") ok = num(o.seed);
    else if (k == "--width") ok = num(o.width);
    else if (k == "--height") ok = num(o.height);
    else if (k == "--frames") ok = num(o.frames);
    else if (k == "--roi") ok = val(o.roi);
    else if (k == "--format") {
      ok = val(o.format) && (oneOf(o.format, {"matte", "png16", "exr"}) || (err = "--format: matte, png16 or exr", false));
    } else if (k == "--colour") {
      ok = val(o.colour) && (oneOf(o.colour, {"auto", "bypass"}) || (err = "--colour: auto or bypass", false));
    } else if (k == "--precision") {
      ok = val(o.precision) && (oneOf(o.precision, {"bf16", "fp8"}) || (err = "--precision: bf16 or fp8", false));
    } else if (k == "--memory") {
      ok = val(o.memory) &&
           (oneOf(o.memory, {"auto", "fast", "balanced", "low"}) || (err = "--memory: auto, fast, balanced or low", false));
    } else if (k == "--chunk") {
      ok = val(o.chunk) &&
           (oneOf(o.chunk, {"auto", "full", "half", "quarter"}) || (err = "--chunk: auto, full, half or quarter", false));
    } else if (k == "--merge") {
      ok = val(o.merge) && (oneOf(o.merge, {"smooth", "flow"}) || (err = "--merge: smooth or flow", false));
    } else if (k == "--hold") {
      ok = val(o.hold) && (oneOf(o.hold, {"auto", "1", "2", "4", "8"}) || (err = "--hold: auto, 1, 2, 4 or 8", false));
    } else if (k == "--dummy-seconds") {
      ok = val(s);
      char* e = nullptr;
      o.dummySeconds = ok ? std::strtod(s.c_str(), &e) : 0.0;
      if (ok && (s.empty() || *e || o.dummySeconds < 0)) ok = false, err = "--dummy-seconds: a number >= 0";
    } else if (k == "--dummy-simulate") {
      ok = val(o.dummySimulate) && (oneOf(o.dummySimulate, {"none", "oom", "crash", "hang"}) ||
                                    (err = "--dummy-simulate: none, oom, crash or hang", false));
    } else {
      err = "unknown option " + a[i] + " (see --help)";
      ok = false;
    }
    if (!ok) return false;
  }
  if (o.help || o.version) return true;
  if (o.roiMargin < 0) return err = "--roi-margin must be >= 0", false;
  if (o.roiFollow && !o.estimate && o.roi != "alpha") return err = "--roi-follow needs --roi alpha", false;
  if (o.estimate) {
    if (o.width <= 0 || o.height <= 0 || o.frames <= 0)
      return err = "--estimate needs --width, --height and --frames (> 0)", false;
    return true;
  }
  if (o.stateDir.empty()) return err = "--state-dir is required", false;
  if (o.stateDir[0] != '/') return err = "--state-dir must be an absolute path", false;
  if (o.in.empty() || o.out.empty() || o.name.empty()) return err = "--in, --out and --name are required", false;
  if (o.name.find('/') != std::string::npos) return err = "--name must not contain '/'", false;
  if (o.first < 0) return err = "--first must be >= 0", false;
  if (!o.jobPython.empty() && o.jobPython.find('/') == std::string::npos)
    return err = "--job-python needs a path (e.g. /usr/bin/python3), not a bare name", false;
  for (auto* p : {&o.config, &o.in, &o.out, &o.result, &o.modelDir, &o.ltxPython, &o.embeddings, &o.jobPython,
                  &o.ocioConfig})
    if (!absolutize(*p, "path", err)) return false;
  if (!o.precision.empty() && o.precision == "bf16" && (o.memory == "balanced" || o.memory == "low"))
    return err = "--memory " + o.memory + " runs fp8 (weight offload): drop --precision bf16", false;
  return true;
}

bool parseBox(const std::string& s, RoiBox& b) {
  return std::sscanf(s.c_str(), "%d,%d,%d,%d", &b.x, &b.y, &b.w, &b.h) == 4 && b.w > 0 && b.h > 0 && b.x >= 0 &&
         b.y >= 0 && s.find_first_not_of("0123456789,") == std::string::npos;
}

// ---- stdout / stderr ----

void out(const std::string& line) {
  std::fputs((line + "\n").c_str(), stdout);
  std::fflush(stdout);
}
void say(const std::string& text) {
  std::fputs(("ltxag-run: " + text + "\n").c_str(), stderr);
  std::fflush(stderr);
}

std::string fmt(double v, int digits = 2) {
  if (!std::isfinite(v)) return "null";
  char b[48];
  std::snprintf(b, sizeof b, "%.*f", digits, v);
  return b;
}

std::string boxJson(const RoiBox& b) {
  return "[" + std::to_string(b.x) + "," + std::to_string(b.y) + "," + std::to_string(b.w) + "," +
         std::to_string(b.h) + "]";
}

// ---- paths and processes ----

// cleanEnvironment (process.h) with `extras` replacing any variable of the same name (getenv takes the first).
Env childEnv(const Env& extras) {
  Env env;
  for (const auto& e : cleanEnvironment()) {
    bool replaced = false;
    for (const auto& x : extras)
      if (e.compare(0, x.find('=') + 1, x, 0, x.find('=') + 1) == 0) replaced = true;
    if (!replaced) env.push_back(e);
  }
  env.insert(env.end(), extras.begin(), extras.end());
  return env;
}

std::string resourcesDir() {
  char buf[PATH_MAX] = {0};
#if defined(__APPLE__)
  uint32_t size = sizeof buf;
  char raw[PATH_MAX] = {0};
  if (_NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, buf)) return "";
#else
  if (!realpath("/proc/self/exe", buf)) return "";
#endif
  std::string p = buf;  // <bundle>/Contents/Resources/bin/ltxag-run
  p = p.substr(0, p.rfind('/'));
  return p.substr(0, p.rfind('/'));
}

bool exists(const std::string& p) {
  struct stat st {};
  return lstat(p.c_str(), &st) == 0;
}

bool mkdirs(const std::string& dir) {
  for (size_t pos = 1; (pos = dir.find('/', pos)) != std::string::npos; ++pos) mkdir(dir.substr(0, pos).c_str(), 0755);
  mkdir(dir.c_str(), 0755);
  struct stat st {};
  return stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

void removeTree(const std::string& path) {
  struct stat st {};
  if (lstat(path.c_str(), &st) != 0) return;
  if (S_ISDIR(st.st_mode)) {
    if (DIR* d = opendir(path.c_str())) {
      std::vector<std::string> names;
      while (dirent* e = readdir(d))
        if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, "..")) names.emplace_back(e->d_name);
      closedir(d);
      for (const auto& n : names) removeTree(path + "/" + n);
    }
    rmdir(path.c_str());
  } else {
    unlink(path.c_str());
  }
}

void removePrefix(const std::string& dir, const std::string& prefix) {
  if (DIR* d = opendir(dir.c_str())) {
    std::vector<std::string> names;
    while (dirent* e = readdir(d))
      if (std::strncmp(e->d_name, prefix.c_str(), prefix.size()) == 0) names.emplace_back(e->d_name);
    closedir(d);
    for (const auto& n : names) unlink((dir + "/" + n).c_str());
  }
}

// Every process whose parent is this one (with the subreaper flag, orphans of job.py too: the resident
// server, which job.py starts in a session of its own).
std::vector<int> childPids() {
  std::vector<int> out;
#if defined(__linux__)
  const int self = getpid();
  if (DIR* d = opendir("/proc")) {
    while (dirent* e = readdir(d)) {
      const int pid = std::atoi(e->d_name);
      if (pid <= 0) continue;
      std::ifstream st("/proc/" + std::string(e->d_name) + "/stat");
      std::string line;
      std::getline(st, line);
      const auto rp = line.rfind(')');
      if (rp == std::string::npos) continue;
      char state = 0;
      int ppid = 0;
      if (std::sscanf(line.c_str() + rp + 1, " %c %d", &state, &ppid) == 2 && ppid == self) out.push_back(pid);
    }
    closedir(d);
  }
#endif
  return out;
}

// No process of this run may survive it: wait up to graceSec for the children (the resident server exits
// by itself after an Unload job), then SIGKILL their process groups and reap them. Also the resident
// server named in <socket>.json (macOS has no subreaper).
void reapAll(double graceSec, const std::string& socket) {
  const auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  bool killed = false;
  for (;;) {
    while (waitpid(-1, nullptr, WNOHANG) > 0) {
    }
    std::vector<int> kids = childPids();
    unsigned serverPid = 0;
    residentWorkerGBAt(socket, serverPid);
    if (serverPid && std::find(kids.begin(), kids.end(), int(serverPid)) == kids.end() && pidAlive(int(serverPid)))
      kids.push_back(int(serverPid));
    if (kids.empty()) return;
    if (elapsed() >= graceSec || gStop) {
      for (int pid : kids) {
        LOGI("cli: killing leftover process %d (%s)", pid, processName(unsigned(pid)).c_str());
        ::kill(-pid, SIGKILL);
        ::kill(pid, SIGKILL);
      }
      if (killed && elapsed() > graceSec + 10) {
        LOGE("cli: processes still alive 10 s after SIGKILL");
        return;
      }
      killed = true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

// ---- memory views (run_plan.h) ----

// Test hook, kept in release builds: the release ctest (package_release.sh, CI) needs it (cli/CLAUDE.md).
// $LTXAG_TEST_VRAM_GB="free,total" / $LTXAG_TEST_RAM_GB="available,total" stand in for NVML
// and /proc/meminfo, so tests plan the same on any machine (cli/tests). Not for users.
bool testPair(const char* env, double& a, double& b) {
  const char* e = std::getenv(env);
  return e && *e && std::sscanf(e, "%lf,%lf", &a, &b) == 2;
}

MemoryProbe cliProbe(const std::string& socket, double simV, double simR) {
  MemoryProbe p;
  p.vram = [simV] {
    VramInfo v;
    double f = 0, t = 0;
    if (testPair("LTXAG_TEST_VRAM_GB", f, t)) {
      v.ok = true, v.freeGB = f, v.totalGB = t, v.name = "test GPU", v.driver = "test";
    } else {
      v = queryVram();
    }
    return simulateVram(v, simV);
  };
  p.ram = [simR] {
    HostRam r;
    double a = 0, t = 0;
    if (testPair("LTXAG_TEST_RAM_GB", a, t))
      r.ok = true, r.availableGB = a, r.totalGB = t;
    else
      r = queryHostRam();
    return simulateRam(r, simR);
  };
  p.residentGB = [socket](unsigned& pid) {
    pid = 0;
    return socket.empty() ? 0.0 : residentWorkerGBAt(socket, pid);
  };
  p.residentRamGB = [socket] { return socket.empty() ? 0.0 : residentWorkerRamGBAt(socket); };
  p.mps = kMps;
  return p;
}

// ---- settings and planning ----

int chunkModeOf(const std::string& c) { return c == "full" ? 1 : c == "half" ? 2 : c == "quarter" ? 3 : 0; }
int holdOf(const std::string& h) { return h == "auto" ? 0 : std::atoi(h.c_str()); }
const char* chunkName(int mode) {
  static const char* const n[] = {"auto", "full", "half", "quarter"};
  return n[mode];
}
const char* sizeName(int idx) { return chunkName(idx + 1); }
bool offloadTier(MemoryTier t) { return t == MemoryTier::Balanced || t == MemoryTier::Low; }

struct Planned {
  MemoryTier requested = MemoryTier::Auto, tier = MemoryTier::Auto;
  Offload offload = Offload::Off;
  int prec = 0;  // 0 bf16, 1 fp8
  std::string precision;  // effective name
  int chunkMode = 0, hold = 0;
  double head = 0.0, simV = 0.0, simR = 0.0;
  bool diskOK = false;
  RunPlan plan;
  PreflightCheck pc;
  std::string refusal;  // non-empty: exit 3
};

// The plugin's process() from the crop size to the preflight (plugin.cpp), with Unload GPU always on (the CLI
// unloads at the end) and a refusal where the plugin would ask Yes/No (never a silent matte-changing switch).
// follow: Follow Subject is actually on (the plugin applies followChunkMode only then; an opaque alpha = no ROI).
Planned planMemory(const MemoryProbe& p, const Options& o, const UserConfig& cfg, int cw, int ch, int n,
                   bool follow) {
  Planned r;
  const RunDefaults d = runDefaults(p.vram(), cfg, kMps);
  r.head = d.headroomGB;
  r.requested = o.memory.empty() ? d.memory : memoryTierFromKey(o.memory);
  if (kMps) r.requested = MemoryTier::Fast;  // offload is CUDA only
  r.prec = o.precision.empty() ? d.precision : o.precision == "fp8" ? 1 : 0;
  if (offloadTier(r.requested)) r.prec = 1;  // Balanced / Low Memory run fp8 (plugin precisionIndex)
  r.chunkMode = chunkModeOf(o.chunk);
  if (follow) r.chunkMode = followChunkMode(r.chunkMode);  // decision 87: Auto takes Quarter
  r.hold = holdOf(o.hold);
  r.simV = simSetting("LTXAG_SIM_VRAM_GB", cfg, "sim_vram_gb");
  r.simR = simSetting("LTXAG_SIM_RAM_GB", cfg, "sim_ram_gb");
  r.diskOK = diskOffloadAllowed(cfg, LTXAG_DEV_BUILD);
  const int planHold = r.hold == 0 ? kAutoMaxHold : r.hold;
  bool unload = true;
  r.tier = r.requested;
  if (r.requested == MemoryTier::Auto) {
    r.tier = pickAutoTier(p, r.chunkMode, r.prec == 1, cw, ch, n, unload, r.head, planHold, r.diskOK);
    if (offloadTier(r.tier) && r.prec == 0) {
      LOGI("memory auto: %s fits but needs fp8 (Precision is bf16): GPU-only, the preflight offers it",
           kMemoryTierNames[int(r.tier)]);
      r.tier = MemoryTier::Fast;
    }
    LOGI("memory auto -> %s", kMemoryTierNames[int(r.tier)]);
  }
  r.offload = offloadFor(p, r.tier, n, cw, ch, r.diskOK);
  r.precision = effectivePrecisionName(r.prec == 1, cfg, kMps);
  r.plan = planRun(p, r.chunkMode, r.prec == 1, r.tier, r.offload, cw, ch, n, unload, r.head, r.hold);
  LOGI("cli: chunk size %s -> %d model frames, overlap %d; frame hold %s; memory %s, offload %s", chunkName(r.chunkMode),
       kSizeLen[r.plan.sizeIdx], r.plan.overlap, o.hold.c_str(), kMemoryTierKeys[int(r.tier)], offloadArg(r.offload));
  unload = true;
  r.pc = checkPreflight(p, r.precision, r.prec == 1, r.plan.modelFrames, cw, ch, n, r.tier,
                        r.requested == MemoryTier::Auto, r.offload, r.diskOK, false, r.head, 0.0, r.simV, r.simR,
                        unload);
  const PreflightCheck& c = r.pc;
  if (c.ramVerdict != RamVerdict::Fits) {
    r.refusal = "not enough host RAM for " + std::string(kMemoryTierKeys[int(r.tier)]) + " mode: needs about " +
                fmt(c.ram.gb, 1) + " GB, " + fmt(c.ramAvailable, 1) + " GB available of " + fmt(c.hr.totalGB, 1) +
                " GB";
    return r;
  }
  std::vector<std::string> issues;
  if (c.gpuShort && c.offer != MemoryTier::Fast)
    issues.push_back("may not fit in GPU memory (needs about " + fmt(c.need, 1) + " GB, " + fmt(c.available, 1) +
                     " GB available); --memory " + kMemoryTierKeys[int(c.offer)] +
                     " would fit (weight offload" + (c.offerOffload == Offload::Disk ? " from disk, very slow" : "") +
                     ", fp8" + (r.prec == 0 ? ": a different matte than bf16" : "") + "): pass it to use it");
  else if (c.gpuShort)
    issues.push_back("may not fit in GPU memory: needs about " + fmt(c.need, 1) + " GB, at most " +
                     fmt(c.available, 1) + " GB available");
  if (c.diskSlow)
    issues.push_back("Low Memory mode would read the model from disk: about 40 minutes per chunk");
  for (size_t i = 0; i < issues.size(); ++i) r.refusal += (i ? "; " : "") + issues[i];
  return r;
}

std::string planJson(const Planned& r, const std::vector<Chunk>* chunks, const RoiBox* crop) {
  std::ostringstream js;
  js << "{\"memory\":" << jsonStr(kMemoryTierKeys[int(r.tier)]) << ",\"memory_requested\":"
     << jsonStr(kMemoryTierKeys[int(r.requested)]) << ",\"offload\":" << jsonStr(offloadArg(r.offload))
     << ",\"precision\":" << jsonStr(r.precision) << ",\"chunk\":" << jsonStr(sizeName(r.plan.sizeIdx))
     << ",\"chunk_requested\":" << jsonStr(chunkName(r.chunkMode)) << ",\"chunk_size\":" << kSizeLen[r.plan.sizeIdx]
     << ",\"overlap\":" << r.plan.overlap << ",\"hold\":" << jsonStr(r.hold == 0 ? "auto" : std::to_string(r.hold))
     << ",\"model_frames\":" << r.plan.modelFrames << ",\"unload\":true,\"reserve_gb\":" << fmt(r.head);
  if (crop) js << ",\"crop\":" << boxJson(*crop);
  js << ",\"chunks\":";
  const std::vector<Chunk>& cs = chunks ? *chunks : r.plan.chunks;
  if (!chunks && r.hold == 0) {
    js << "null";  // Auto hold: planned from the motion while staging
  } else {
    js << "[";
    for (size_t i = 0; i < cs.size(); ++i)
      js << (i ? "," : "") << "[" << cs[i].start << "," << cs[i].len << "," << cs[i].hold << "]";
    js << "]";
  }
  js << ",\"refusal\":" << (r.refusal.empty() ? std::string("null") : jsonStr(r.refusal)) << "}";
  return js.str();
}

// ---- the record ----

struct Record {
  std::string state = "failed", message;
  int exitCode = kExitFailed;
  std::string settings = "null", plan = "null", chunks = "null", roi = "null", sha = "null", modelFiles = "[]",
              runtimeCommit = "null", gpu = "null", chunkSeconds = "[]", emptyFrames = "[]", outputs = "null",
              emptyChunks = "[]",  // decision 86: [[chunk number, first, last plate frame], ...]
              retriedChunks = "[]", skippedFrames = "[]";  // decision 87: [[n, first, last, found]], plate numbers
  long plateFirst = -1, plateLast = -1;
  double totalSeconds = 0.0;
};

void finish(const Options& o, const Record& r) {
  std::ostringstream js;
  js << "{\"tool\":\"ltxag-run\",\"version\":" << jsonStr(LTXAG_VERSION) << ",\"git\":" << jsonStr(LTXAG_GIT)
     << ",\"runtime_commit\":" << r.runtimeCommit << ",\"model_files\":" << r.modelFiles
     << ",\"settings\":" << r.settings << ",\"plan\":" << r.plan << ",\"chunks\":" << r.chunks
     << ",\"roi\":" << r.roi << ",\"chunk_seconds\":" << r.chunkSeconds << ",\"total_seconds\":"
     << fmt(r.totalSeconds) << ",\"empty_frames\":" << r.emptyFrames << ",\"empty_chunks\":" << r.emptyChunks
     << ",\"retried_chunks\":" << r.retriedChunks << ",\"skipped_frames\":" << r.skippedFrames
     << ",\"plate_first\":"
     << (r.plateFirst < 0 ? std::string("null") : std::to_string(r.plateFirst)) << ",\"plate_last\":"
     << (r.plateLast < 0 ? std::string("null") : std::to_string(r.plateLast)) << ",\"input_sha256\":" << r.sha
     << ",\"outputs\":" << r.outputs << ",\"gpu\":" << r.gpu << ",\"state\":" << jsonStr(r.state)
     << ",\"message\":" << jsonStr(r.message) << ",\"exit_code\":" << r.exitCode << "}";
  const std::string j = js.str();
  if (!o.result.empty()) {
    const std::string tmp = o.result + ".tmp" + std::to_string(getpid());
    std::ofstream f(tmp);
    f << j << "\n";
    f.close();
    if (!f || std::rename(tmp.c_str(), o.result.c_str()) != 0) say("could not write --result " + o.result);
  }
  LOGI("cli: end: %s (exit %d) %s", r.state.c_str(), r.exitCode, r.message.c_str());
  out(j);
}

int fail(const Options& o, Record& r, int code, const std::string& kind, const std::string& msg) {
  r.exitCode = code;
  r.state = code == kExitRefused ? "refused" : code == kExitCancelled ? "cancelled" : "failed";
  r.message = msg;
  if (code != kExitCancelled) out("ltxag error " + kind + " " + msg);
  say(msg);
  finish(o, r);
  return code;
}

std::string modelFilesJson(const std::string& res, const std::string& modelDir) {
  const std::string man = readFile(res + "/helper/model_manifest.json");
  std::string js = "[";
  const std::string key = "\"path\": \"";
  size_t p = man.find("\"files\"");
  bool firstItem = true;
  while (p != std::string::npos && (p = man.find(key, p)) != std::string::npos) {
    p += key.size();
    const std::string rel = man.substr(p, man.find('"', p) - p);
    struct stat st {};
    const bool ok = stat((modelDir + "/" + rel).c_str(), &st) == 0;
    js += std::string(firstItem ? "" : ",") + "{\"path\":" + jsonStr(rel) +
          ",\"bytes\":" + (ok ? std::to_string((long long)st.st_size) : std::string("null")) + "}";
    firstItem = false;
  }
  return js + "]";
}

// ---- the input file ----

struct Input {
  int fd = -1;
  FrameFileHeader hdr{};
  size_t frameValues = 0;
  ~Input() {
    if (fd >= 0) close(fd);
  }
  bool open(const std::string& path, std::string& err) {
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return err = "cannot open --in " + path + ": " + std::strerror(errno), false;
    if (pread(fd, &hdr, sizeof hdr, 0) != ssize_t(sizeof hdr)) return err = "--in: short header", false;
    if (std::memcmp(hdr.magic, "LTXA", 4) != 0 || hdr.version != kTransportVersion)
      return err = "--in: not an LTXA version 1 file", false;
    if (hdr.width == 0 || hdr.height == 0 || hdr.frames == 0 || (hdr.channels != 3 && hdr.channels != 4))
      return err = "--in: bad header (W, H, N > 0 and C = 3 or 4 needed)", false;
    frameValues = size_t(hdr.width) * hdr.height * hdr.channels;
    struct stat st {};
    fstat(fd, &st);
    const unsigned long long want = sizeof hdr + 2ULL * frameValues * hdr.frames;
    if ((unsigned long long)st.st_size != want)
      return err = "--in: size " + std::to_string((long long)st.st_size) + " bytes, the header needs " +
                   std::to_string(want),
             false;
    return true;
  }
  bool read(int f, std::vector<uint16_t>& halves) {
    halves.resize(frameValues);
    const size_t bytes = frameValues * 2;
    size_t got = 0;
    const off_t base = off_t(sizeof hdr) + off_t(f) * off_t(bytes);
    while (got < bytes) {
      const ssize_t k = pread(fd, reinterpret_cast<char*>(halves.data()) + got, bytes - got, base + off_t(got));
      if (k <= 0) return false;
      got += size_t(k);
    }
    return true;
  }
};

// ---- estimate ----

int runEstimate(const Options& o) {
  setLogLevel(LogLevel(int(LogLevel::Error) + 1));  // nothing is written (no state folder)
  const UserConfig cfg = o.config.empty() ? UserConfig() : loadUserConfigFrom(o.config);
  RoiBox crop{0, 0, o.width, o.height};
  bool hasCrop = false;
  if (o.roi != "alpha" && o.roi != "none") {
    RoiBox b{};
    if (!parseBox(o.roi, b) || b.x + b.w > o.width || b.y + b.h > o.height) {
      say("--roi: X,Y,W,H inside the frame expected");
      return kExitUsage;
    }
    RoiBounds bounds;
    bounds.include(b.x, b.y);
    bounds.include(b.x + b.w - 1, b.y + b.h - 1);
    crop = expandRoi(bounds, o.roiMargin, o.width, o.height);
    hasCrop = true;
  }
  const MemoryProbe p = cliProbe(o.stateDir.empty() ? "" : o.stateDir + "/run/worker.sock",
                                 simSetting("LTXAG_SIM_VRAM_GB", cfg, "sim_vram_gb"),
                                 simSetting("LTXAG_SIM_RAM_GB", cfg, "sim_ram_gb"));
  Planned r = planMemory(p, o, cfg, crop.w, crop.h, o.frames, o.roiFollow);  // no alpha to resolve
  if (std::max(crop.w, crop.h) >= kMaxLongSide)
    r.refusal = "the frame or ROI is " + std::to_string(crop.w) + "x" + std::to_string(crop.h) +
                ": too large for the LTX model (6K and above)";
  std::ostringstream js;
  js << "{\"plan\":" << planJson(r, nullptr, hasCrop ? &crop : nullptr) << ",\"need_gb\":" << fmt(r.pc.need)
     << ",\"available_gb\":" << fmt(r.pc.available) << ",\"fits\":" << (r.refusal.empty() ? "true" : "false")
     << ",\"ram_need_gb\":" << fmt(r.pc.ram.gb) << "}";
  out(js.str());
  return 0;
}

// ---- a run ----

int runJob(const Options& o) {
  const auto t0 = std::chrono::steady_clock::now();
  auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  Record rec;
  const std::string state = o.stateDir;
  const std::string socket = state + "/run/worker.sock";
  if (socket.size() >= 100)  // sockaddr_un.sun_path is 104 (macOS) / 108 (Linux) bytes
    return fail(o, rec, kExitUsage, "usage", "--state-dir is too long for a Unix socket path (keep it under 80 characters)");
  if (!mkdirs(state + "/logs") || !mkdirs(state + "/run") || !mkdirs(state + "/staging") || !mkdirs(state + "/cache"))
    return fail(o, rec, kExitUsage, "usage", "cannot create the state folder " + state);
  setLogDir(state + "/logs");
  setenv("LTXAG_STATE_DIR", state.c_str(), 1);
  const UserConfig cfgFile = o.config.empty() ? UserConfig() : loadUserConfigFrom(o.config);
  if (!o.config.empty() && access(o.config.c_str(), R_OK) != 0)
    return fail(o, rec, kExitUsage, "usage", "cannot read --config " + o.config);
  logConfigureWith(&cfgFile);
  rotateLogs();
  LOGI("cli: ltxag-run %s git %s pid %d, state %s, config %s", LTXAG_VERSION, LTXAG_GIT, int(getpid()),
       state.c_str(), o.config.empty() ? "(none)" : o.config.c_str());
  for (const auto& l : platformSnapshot()) LOGI("cli: %s", l.c_str());

  // One run per state folder: the resident worker, staging and log belong to it.
  const int lockFd = ::open((state + "/ltxag-run.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
  if (lockFd < 0 || flock(lockFd, LOCK_EX | LOCK_NB) != 0)
    return fail(o, rec, kExitRefused, "busy", "another ltxag-run is using the state folder " + state);
  // Our resident worker never outlives a run, so a record of one found under the lock is stale (a killed server
  // cannot remove it). Trusting it would count its memory, wait on its dead socket and let reapAll kill
  // whatever process now has its pid (review of PR #14).
  for (const char* f : {"/run/worker.sock.json", "/run/worker.sock"})
    if (::unlink((state + f).c_str()) == 0) LOGI("cli: removed a stale %s from an earlier run", f + 1);

  UserConfig cfg = cfgFile;
  if (!o.modelDir.empty()) cfg["model_dir"] = o.modelDir;
  if (!o.ltxPython.empty()) cfg["ltx_python"] = o.ltxPython;
  std::string modelDir = cfg.count("model_dir") ? cfg.at("model_dir") : "";
  while (modelDir.size() > 1 && modelDir.back() == '/') modelDir.pop_back();
  const std::string ltxPython = cfg.count("ltx_python") ? cfg.at("ltx_python") : "";
  const std::string res = resourcesDir();
  if (res.empty() || !exists(res + "/worker/job.py"))
    return fail(o, rec, kExitFailed, "internal", "the bundle's worker folder is missing (resources " + res + ")");
#if defined(__APPLE__)
  const std::string jobPython = !o.jobPython.empty() ? o.jobPython : !ltxPython.empty() ? ltxPython : "/usr/bin/python3";
#else
  const std::string jobPython = o.jobPython.empty() ? "/usr/bin/python3" : o.jobPython;
#endif
  rec.runtimeCommit = cfg.count("runtime_commit")
                          ? jsonStr(cfg.at("runtime_commit"))
                          : jsonStr(jsonField(readFile(res + "/helper/model_manifest.json"), "commit"));
  std::string embeddings = o.embeddings;
  if (embeddings.empty() && cfg.count("cache_dir")) embeddings = cfg.at("cache_dir") + "/prompt-empty.safetensors";
  if (!o.dummy) {
    // Decision 38: the same gate as a release build of the plugin (licence accepted, Setup finished).
    if (!(cfg.count("licence_accepted") && cfg.count("licence_hash") &&
          cfg.at("licence_hash") == licenceHashOf(res + "/licence.txt")))
      return fail(o, rec, kExitUsage, "setup",
                  "the LTX licence is not accepted in the config (licence_accepted / licence_hash, written by the "
                  "plugin's Setup tab)");
    struct stat st {};
    if (ltxPython.empty() || stat(ltxPython.c_str(), &st) != 0)
      return fail(o, rec, kExitUsage, "setup", "the LTX runtime is not installed (no ltx_python; --config or --ltx-python)");
    if (modelDir.empty() || stat((modelDir + "/diffusion_models").c_str(), &st) != 0)
      return fail(o, rec, kExitUsage, "setup", "no models found in the model folder: " + modelDir);
    if (embeddings.empty() || stat(embeddings.c_str(), &st) != 0)
      return fail(o, rec, kExitUsage, "setup",
                  "no prompt cache (prompt-empty.safetensors): pass --embeddings or set cache_dir in the config");
    rec.modelFiles = modelFilesJson(res, modelDir);
  }
  // Nothing under the caller's home (it may be another user's, or unreadable): the children's HOME and
  // the caches torch, Triton and CUDA would put there live in the state folder.
  mkdirs(state + "/home/.cache/triton");
  Env extras = {"LTXAG_STATE_DIR=" + state,
                "LTXAG_LOG_LEVEL=" + std::string(logLevel() == LogLevel::Debug ? "debug" : "info"),
                "HOME=" + state + "/home", "XDG_CACHE_HOME=" + state + "/home/.cache",
                "TRITON_CACHE_DIR=" + state + "/home/.cache/triton",
                "TORCHINDUCTOR_CACHE_DIR=" + state + "/home/.cache/torchinductor",
                "CUDA_CACHE_PATH=" + state + "/home/.nv/ComputeCache"};
  const Env env = childEnv(extras);
  if (!o.config.empty()) extras.push_back("LTXAG_CONFIG=" + o.config);
  const Env jobEnv = childEnv(extras);
  {  // job.py and the export need numpy under this python
    WorkerProcess check;
    std::string err;
    if (!check.start({jobPython, "-I", "-c", "import numpy"}, env, err) ||
        [&] {
          std::vector<std::string> l;
          while (check.readLines(1000, l)) {
          }
          const int st = check.wait();
          return !(WIFEXITED(st) && WEXITSTATUS(st) == 0);
        }())
      return fail(o, rec, kExitUsage, "setup", "the job python " + jobPython + " cannot import numpy (--job-python)");
  }

  // The input.
  Input in;
  std::string err;
  if (!in.open(o.in, err)) return fail(o, rec, kExitUsage, "input", err);
  const int W = int(in.hdr.width), H = int(in.hdr.height), N = int(in.hdr.frames), C = int(in.hdr.channels);
  rec.plateFirst = o.first, rec.plateLast = long(o.first) + N - 1;
  if ((o.blackOut || o.limit) && C != 4)
    return fail(o, rec, kExitUsage, "usage", "--black-out and --limit need an RGBA input (C = 4)");
  RoiBox explicitBox{};
  if (o.roi != "alpha" && o.roi != "none" && (!parseBox(o.roi, explicitBox) || explicitBox.x + explicitBox.w > W ||
                                              explicitBox.y + explicitBox.h > H))
    return fail(o, rec, kExitUsage, "usage", "--roi: alpha, none or X,Y,W,H inside the " + std::to_string(W) + "x" +
                                                 std::to_string(H) + " frame");

  // Outputs: checked before anything runs.
  const char* ext = o.format == "png16" ? "png" : o.format == "exr" ? "exr" : "matte";
  auto outName = [&](int f) {
    char b[32];
    std::snprintf(b, sizeof b, ".%04d.", o.first + f);
    return o.name + b + ext;
  };
  if (!mkdirs(o.out) || access(o.out.c_str(), W_OK) != 0)
    return fail(o, rec, kExitUsage, "usage", "cannot write to --out " + o.out);
  rec.outputs = jsonStr(o.out + "/" + o.name + ".%04d." + ext);
  if (!o.overwrite) {
    std::vector<std::string> there;
    for (int f = 0; f < N; ++f)
      if (exists(o.out + "/" + outName(f))) there.push_back(outName(f));
    if (!there.empty())
      return fail(o, rec, kExitExists, "exists",
                  std::to_string(there.size()) + " output(s) exist, e.g. " + there[0] + " (--overwrite replaces them)");
  }

  // Pass 1 (as the plugin's computeRoi): the alpha over the whole clip, and the input's hash.
  Sha256 sha;
  sha.update(&in.hdr, sizeof in.hdr);
  RoiScan scan;
  std::vector<uint16_t> halves;
  std::vector<float> px(in.frameValues);
  const bool scanAlpha = o.roi == "alpha" && C == 4;
  if (o.roiFollow && C != 4) return fail(o, rec, kExitUsage, "usage", "--roi-follow needs an RGBA input (C = 4)");
  for (int f = 0; f < N; ++f) {
    if (gStop) return fail(o, rec, kExitCancelled, "cancelled", "cancelled while reading the input");
    if (!in.read(f, halves)) return fail(o, rec, kExitUsage, "input", "cannot read frame " + std::to_string(f));
    sha.update(halves.data(), halves.size() * 2);
    if (scanAlpha) {
      halfToFloat(halves.data(), px.data(), px.size());
      if (o.roiFollow) scan.beginFrame();
      for (int y = 0; y < H; ++y) scan.addRow(px.data() + size_t(y) * W * C, C, W, y);
    }
  }
  rec.sha = jsonStr(sha.hex());
  RoiBox box{0, 0, W, H};
  bool useRoi = false;
  if (scanAlpha) {
    const RoiOutcome ro = roiFromScan(scan, o.roiMargin, W, H, box);
    if (ro == RoiOutcome::Empty) return fail(o, rec, kExitUsage, "input", roiEmptyMessage());
    useRoi = ro == RoiOutcome::Box;
    if (!useRoi) LOGI("cli: input alpha opaque in all %d frames: no ROI, whole frame", N);
  }
  // Decision 87: Follow Subject, as the plugin's computeRoi (a moving crop; empty-alpha frames not staged).
  FollowPath path;
  const bool follow = useRoi && o.roiFollow && followPath(scan.frames, o.roiMargin, W, H, path);
  if (follow) box = {0, 0, path.w, path.h};
  const std::vector<int> staged = stagedFrames(N, o.reverse, follow ? &path.empty : nullptr);
  const int Ns = int(staged.size());
  if (follow) {
    std::string sk = "[";
    for (int f = 0; f < N; ++f)
      if (path.empty[size_t(f)]) sk += std::string(sk.size() > 1 ? "," : "") + std::to_string(o.first + f);
    rec.skippedFrames = sk + "]";
    LOGI("cli: ROI follow subject: crop %dx%d, %d of %d frames with an empty alpha (not processed, black), "
         "%zu segment(s)", path.w, path.h, path.emptyCount(), N, segmentLengths(staged).size());
  } else if (o.roi != "alpha" && o.roi != "none") {
    RoiBounds b;
    b.include(explicitBox.x, explicitBox.y);
    b.include(explicitBox.x + explicitBox.w - 1, explicitBox.y + explicitBox.h - 1);
    box = expandRoi(b, o.roiMargin, W, H);
    useRoi = true;
  }
  if (follow) {  // decision 87: per frame [x, y] of the crop (null: skipped), and its size
    std::string pj = "[";
    for (int f = 0; f < N; ++f)
      pj += std::string(f ? "," : "") + (path.empty[size_t(f)] ? std::string("null")
                                                                : "[" + std::to_string(path.x[size_t(f)]) + "," +
                                                                      std::to_string(path.y[size_t(f)]) + "]");
    rec.roi = "{\"follow\":true,\"w\":" + std::to_string(box.w) + ",\"h\":" + std::to_string(box.h) +
              ",\"path\":" + pj + "]}";
  } else if (useRoi) {
    rec.roi = boxJson(box);
    LOGI("cli: ROI (%s), margin %d -> crop x %d y %d %dx%d of %dx%d, black out %d", o.roi.c_str(), o.roiMargin, box.x,
         box.y, box.w, box.h, W, H, int(o.blackOut));
  }
  if (std::max(box.w, box.h) >= kMaxLongSide)
    return fail(o, rec, kExitRefused, "too_large",
                std::string(useRoi ? "the ROI" : "the frame") + " is " + std::to_string(box.w) + "x" +
                    std::to_string(box.h) + ": too large for the LTX model (6K and above are not supported)");

  // Memory tier, chunk plan and preflight: the plugin's code (run_plan.h).
  const MemoryProbe probe = cliProbe(socket, simSetting("LTXAG_SIM_VRAM_GB", cfg, "sim_vram_gb"),
                                     simSetting("LTXAG_SIM_RAM_GB", cfg, "sim_ram_gb"));
  Planned pl = planMemory(probe, o, cfg, box.w, box.h, Ns, follow);
  if (follow && pl.hold != 0)  // decision 87: per segment (no chunk spans a skipped frame)
    pl.plan.chunks = planSegments(segmentLengths(staged), pl.plan.sizeIdx, pl.hold, pl.plan.overlap, {});
  if (kMps && pl.prec == 1)
    return fail(o, rec, kExitUsage, "usage", "fp8 is not available on Apple Silicon (MPS has no fp8 type)");
  auto settingsJson = [&](const Planned& p) {
    std::ostringstream js;
    js << "{\"colour\":" << jsonStr(o.colour) << ",\"colour_tag\":" << jsonStr(o.colour == "auto" ? o.colourTag : "")
       << ",\"precision\":" << jsonStr(p.precision) << ",\"memory\":" << jsonStr(kMemoryTierKeys[int(p.tier)])
       << ",\"memory_requested\":" << jsonStr(kMemoryTierKeys[int(p.requested)])
       << ",\"offload\":" << jsonStr(offloadArg(p.offload)) << ",\"chunk\":" << jsonStr(sizeName(p.plan.sizeIdx))
       << ",\"chunk_requested\":" << jsonStr(o.chunk) << ",\"merge\":" << jsonStr(o.merge)
       << ",\"hold\":" << jsonStr(o.hold) << ",\"direction\":" << jsonStr(o.reverse ? "reverse" : "forward")
       << ",\"roi\":" << jsonStr(o.roi) << ",\"roi_margin\":" << o.roiMargin
       << ",\"roi_follow\":" << (follow ? "true" : "false")
       << ",\"black_out\":" << (o.blackOut ? "true" : "false") << ",\"limit\":" << (o.limit ? "true" : "false")
       << ",\"seed\":" << o.seed << ",\"unload\":true,\"reserve_gb\":" << fmt(p.head)
       << ",\"format\":" << jsonStr(o.format) << ",\"worker\":" << jsonStr(o.dummy ? "dummy" : "ltx") << "}";
    return js.str();
  };
  rec.settings = settingsJson(pl);
  rec.plan = planJson(pl, nullptr, useRoi ? &box : nullptr);
  rec.gpu = "{\"name\":" + jsonStr(pl.pc.v.name) + ",\"driver\":" + jsonStr(pl.pc.v.driver) +
            ",\"vram_total_gb\":" + (pl.pc.v.ok ? fmt(pl.pc.v.totalGB) : std::string("null")) +
            ",\"vram_peak_gb\":null}";
  if (!pl.refusal.empty()) return fail(o, rec, kExitRefused, "refused", pl.refusal);

  // Pass 2: stage the crop as the plugin does (CropStager), measuring motion for Auto hold.
  const std::string jobId = std::to_string(getpid()) + "-0-" + std::to_string(std::time(nullptr));
  LogScope scope("cli", jobId);
  const std::string staging = state + "/staging";
  const std::string input = staging + "/ltxag_job_" + jobId + "_in.bin";
  const std::string cacheRoot = state + "/cache/" + jobId;
  auto cleanup = [&] {
    removePrefix(staging, "ltxag_job_" + jobId);
    removeTree(cacheRoot);
  };
  {
    FrameWriter writer;
    if (!writer.open(input, uint32_t(box.w), uint32_t(box.h), uint32_t(Ns), err)) {
      cleanup();
      return fail(o, rec, kExitFailed, "staging", err);
    }
    std::unique_ptr<MotionAnalyzer> analyzer;
    if (pl.hold == 0) analyzer.reset(new MotionAnalyzer(box.w, box.h));
    CropStager stager(box, W, useRoi, o.blackOut, analyzer.get());
    std::vector<double> motion(size_t(Ns), 0.0);
    std::vector<uint16_t> frame(size_t(box.w) * box.h * 3);
    const auto ts = std::chrono::steady_clock::now();
    for (int s = 0; s < Ns; ++s) {  // decisions 84/87: staged position s holds frame staged[s]
      if (gStop) {
        writer.close();
        cleanup();
        return fail(o, rec, kExitCancelled, "cancelled", "cancelled while staging");
      }
      const int f = staged[size_t(s)];
      if (!in.read(f, halves)) {
        writer.close();
        cleanup();
        return fail(o, rec, kExitUsage, "input", "cannot read frame " + std::to_string(f));
      }
      halfToFloat(halves.data(), px.data(), px.size());
      if (follow) stager.setOrigin(path.x[size_t(f)], path.y[size_t(f)]);
      const int y0 = follow ? path.y[size_t(f)] : box.y;
      for (int y = 0; y < box.h; ++y)
        stager.row(y, px.data() + size_t(y0 + y) * W * C, C, frame.data() + size_t(y) * box.w * 3);
      if (analyzer) motion[s] = analyzer->endFrame();  // in the order the model sees (75)
      if (!writer.writeFrame(frame.data(), err)) {
        writer.close();
        cleanup();
        return fail(o, rec, kExitFailed, "staging", err);
      }
    }
    writer.close();
    LOGI("cli: staged %d frames %dx%d%s in %.2f s", Ns, box.w, box.h, o.reverse ? " (reverse, last frame first)" : "",
         std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count());
    if (pl.hold == 0) {
      pl.plan.chunks = follow ? planSegments(segmentLengths(staged), pl.plan.sizeIdx, 0, 0, motion)
                              : planAutoChunks(autoHolds(motion), pl.plan.sizeIdx);
      std::string s;
      for (const auto& c : pl.plan.chunks)
        s += (s.empty() ? "" : " ") + std::to_string(c.start) + "+" + std::to_string(c.len) + "@" +
             std::to_string(c.hold) + "x";
      LOGI("cli: auto hold: %d chunk(s) %s; %d model frames for %d frames", int(pl.plan.chunks.size()), s.c_str(),
           planModelFrames(pl.plan.chunks), Ns);
    }
  }
  const std::vector<Chunk>& chunks = pl.plan.chunks;
  {
    std::string cj = "[";
    for (size_t i = 0; i < chunks.size(); ++i)
      cj += std::string(i ? "," : "") + "[" + std::to_string(chunks[i].start) + "," + std::to_string(chunks[i].len) +
            "," + std::to_string(chunks[i].hold) + "]";
    rec.chunks = cj + "]";
    rec.plan = planJson(pl, &chunks, useRoi ? &box : nullptr);
  }

  // The manifest, as the plugin writes it (manifestJson). Keys are per frame of this run (a private cache).
  std::vector<std::string> keys(N);
  for (int f = 0; f < N; ++f) keys[f] = matteKey(uint64_t(f), "ltxag-run|" + jobId);
  ManifestSpec ms;
  ms.jobId = jobId, ms.nodeId = "cli", ms.input = input;
  ms.width = box.w, ms.height = box.h, ms.fullWidth = W, ms.fullHeight = H, ms.frames = Ns;
  ms.useRoi = useRoi, ms.roi = box;
  ms.flowMerge = o.merge == "flow";
  ms.chunks = chunks, ms.overlap = pl.plan.overlap;
  for (int s = 0; s < Ns; ++s) ms.keys.push_back(keys[size_t(staged[size_t(s)])]);  // staged order (84, 87)
  ms.reverse = o.reverse, ms.firstFrame = o.first;
  if (follow) {  // decision 87, as the plugin
    for (int f : staged) {
      ms.roiPath.emplace_back(path.x[size_t(f)], path.y[size_t(f)]);
      ms.frameNumbers.push_back(o.first + f);
    }
    ms.roi = {ms.roiPath[0].first, ms.roiPath[0].second, box.w, box.h};
    if (!cfg.count("follow_retry") || cfg.at("follow_retry") != "0") ms.emptyRetryOverlap = kSizeOverlap[pl.plan.sizeIdx];
  }
  ms.cacheRoot = cacheRoot;
  ms.worker = res + (o.dummy ? "/worker/dummy_worker.py" : "/worker/ltx_worker.py");
  if (!o.dummy && std::getenv("LTXAG_TEST_WORKER") && *std::getenv("LTXAG_TEST_WORKER"))
    ms.worker = std::getenv("LTXAG_TEST_WORKER");  // test hook: cli/tests/fake_server.py, no GPU needed
  ms.colour = o.colour == "auto" ? "Auto" : "Bypass";
  ms.colourTag = o.colour == "auto" ? o.colourTag : "";
  if (!o.dummy) {
    ms.real = true;
    ms.workerPython = ltxPython, ms.modelDir = modelDir, ms.embeddings = embeddings, ms.workerSocket = socket;
    ms.seed = o.seed;
    ms.ocioConfig = o.ocioConfig;
  }
  ms.unload = true;
  ms.seconds = o.dummySeconds, ms.simulate = o.dummySimulate;
  ms.precision = pl.precision, ms.memory = kMemoryTierKeys[int(pl.tier)], ms.offload = offloadArg(pl.offload);
  ms.simVramGB = pl.simV, ms.simRamGB = pl.simR;
  ms.vramJson = preflightJson(pl.pc, pl.tier, pl.offload, false, pl.simV, pl.simR);
  ms.flamePid = getpid();  // the resident server exits when this process is gone
  ms.title = "LTX Alpha Gen - " + std::to_string(Ns) + " frames";
  const std::string manifest = staging + "/ltxag_job_" + jobId + ".json";
  {
    std::ofstream mf(manifest);
    mf << manifestJson(ms);
    if (!mf) {
      cleanup();
      return fail(o, rec, kExitFailed, "staging", "cannot write the manifest " + manifest);
    }
  }
  out("ltxag plan chunks=" + std::to_string(chunks.size()) + " frames=" + std::to_string(N) + " roi=" +
      (follow ? "follow:" + std::to_string(box.w) + "x" + std::to_string(box.h)
       : useRoi ? std::to_string(box.x) + "," + std::to_string(box.y) + "," + std::to_string(box.w) + "," +
                    std::to_string(box.h)
              : std::string("none")));
  say("processing " + std::to_string(Ns) + " frames in " + std::to_string(chunks.size()) + " chunk(s), " +
      pl.precision + ", memory " + kMemoryTierKeys[int(pl.tier)]);

  // job.py in the foreground. Its progress and the worker's lines come back as "ltxag ..." lines.
  std::vector<double> chunkSeconds;
  double lastChunkT = seconds();
  std::string vramLine;
  int jobStatus = 0;
  {
    WorkerProcess job;
    if (!job.start({jobPython, "-I", "-B", res + "/worker/job.py", manifest, "--no-ui", "--events"}, jobEnv, err)) {
      cleanup();
      return fail(o, rec, kExitFailed, "internal", "could not start job.py: " + err);
    }
    LOGI("cli: job.py pid %d (python %s, worker %s)", int(job.pid()), jobPython.c_str(), o.dummy ? "dummy" : "ltx");
    std::chrono::steady_clock::time_point termSent;
    bool termed = false, killed = false;
    for (;;) {
      if (gStop && !termed) {
        LOGI("cli: signal %d: cancelling job.py", int(gStop));
        ::kill(job.pid(), SIGTERM);  // job.py cancels: kills its worker, removes its files
        termSent = std::chrono::steady_clock::now(), termed = true;
      }
      if (termed && !killed && std::chrono::steady_clock::now() - termSent > std::chrono::seconds(20)) {
        LOGW("cli: job.py did not end 20 s after SIGTERM: SIGKILL");
        job.kill();
        killed = true;
      }
      std::vector<std::string> lines;
      const bool open = job.readLines(200, lines);
      for (const auto& l : lines) {
        if (l.rfind("ltxag vram ", 0) == 0) {
          vramLine = l.substr(11);
        } else if (l.rfind("ltxag chunk_done ", 0) == 0) {
          const double now = seconds();
          chunkSeconds.push_back(now - lastChunkT);
          lastChunkT = now;
          out(l);
        } else if (l.rfind("ltxag ", 0) == 0) {
          out(l);
        } else {
          std::fputs((l + "\n").c_str(), stderr);
        }
      }
      if (!open) break;
    }
    jobStatus = job.wait();
  }
  {
    std::string cs = "[";
    for (size_t i = 0; i < chunkSeconds.size(); ++i) cs += std::string(i ? "," : "") + fmt(chunkSeconds[i]);
    rec.chunkSeconds = cs + "]";
  }
  if (!vramLine.empty()) {
    double minFree = 0, alloc = 0, reserved = 0;
    if (std::sscanf(vramLine.c_str(), "%lf %lf %lf", &minFree, &alloc, &reserved) == 3)
      rec.gpu = "{\"name\":" + jsonStr(pl.pc.v.name) + ",\"driver\":" + jsonStr(pl.pc.v.driver) +
                ",\"vram_total_gb\":" + (pl.pc.v.ok ? fmt(pl.pc.v.totalGB) : std::string("null")) +
                ",\"vram_peak_gb\":" + fmt(pl.pc.v.freeGB + pl.pc.reusable - minFree) +
                ",\"torch_peak_reserved_gb\":" + fmt(reserved) + "}";
  }
  const std::string status = readFile(cacheRoot + "/jobs/" + jobId + ".json");
  std::string jobState = jsonField(status, "state"), jobMessage = jsonField(status, "message");
  if (!jsonList(status, "empty_chunks").empty()) {  // decision 86: job.py's plate numbers (first_frame = --first)
    rec.emptyChunks = jsonList(status, "empty_chunks");
  }
  if (!jsonList(status, "retried_chunks").empty()) rec.retriedChunks = jsonList(status, "retried_chunks");  // 87
  if (!jsonField(status, "warning").empty()) say("warning: " + jsonField(status, "warning"));
  LOGI("cli: job.py ended (status %d): %s %s", jobStatus, jobState.c_str(), jobMessage.c_str());
  rec.totalSeconds = seconds();

  if (gStop || jobState == "cancelled") {
    reapAll(5.0, socket);
    cleanup();
    rec.totalSeconds = seconds();
    return fail(o, rec, kExitCancelled, "cancelled", "cancelled");
  }
  if (jobState != "done") {
    reapAll(30.0, socket);
    cleanup();
    rec.totalSeconds = seconds();
    std::string kind = "internal", text = jobMessage;
    const auto sp = jobMessage.find(' ');
    if (sp != std::string::npos && oneOf(jobMessage.substr(0, sp), {"oom", "input", "internal", "too_large"}))
      kind = jobMessage.substr(0, sp), text = jobMessage.substr(sp + 1);
    if (status.empty()) text = "job.py ended without a status (wait status " + std::to_string(jobStatus) + "); see the log";
    return fail(o, rec, kExitFailed, kind, text.empty() ? "failed" : text);
  }

  // Export into a folder of our own next to the outputs, then move the files into place.
  const std::string tmpOut = o.out + "/.ltxag-run-" + jobId;
  if (!mkdirs(tmpOut)) {
    cleanup();
    return fail(o, rec, kExitFailed, "export", "cannot create " + tmpOut);
  }
  const std::string spec = staging + "/ltxag_job_" + jobId + "_export.json";
  {
    std::ostringstream js;
    js << "{\"cache_root\":" << jsonStr(cacheRoot) << ",\"keys\":[";
    for (int f = 0; f < N; ++f)  // decision 87: "" = a skipped frame (empty alpha): black
      js << (f ? "," : "") << jsonStr(follow && path.empty[size_t(f)] ? std::string() : keys[f]);
    js << "],\"width\":" << W << ",\"height\":" << H << ",\"input\":" << jsonStr(o.in)
       << ",\"limit\":" << (o.limit && useRoi ? "true" : "false") << ",\"first\":" << o.first
       << ",\"out_dir\":" << jsonStr(tmpOut) << ",\"name\":" << jsonStr(o.name) << ",\"format\":" << jsonStr(o.format)
       << "}";
    std::ofstream sf(spec);
    sf << js.str();
  }
  std::string exportResult;
  bool exportOk = false;
  {
    WorkerProcess ex;
    if (ex.start({jobPython, "-I", "-B", res + "/worker/cli_export.py", spec}, env, err)) {
      for (;;) {
        if (gStop) ex.kill();
        std::vector<std::string> lines;
        const bool open = ex.readLines(200, lines);
        for (const auto& l : lines) {
          if (!l.empty() && l[0] == '{') exportResult = l;
          else std::fputs((l + "\n").c_str(), stderr);
        }
        if (!open) break;
      }
      const int st = ex.wait();
      exportOk = WIFEXITED(st) && WEXITSTATUS(st) == 0 && !exportResult.empty();
    } else {
      LOGE("cli: export not started: %s", err.c_str());
    }
  }
  if (gStop || !exportOk) {
    removeTree(tmpOut);
    reapAll(gStop ? 5.0 : 30.0, socket);
    cleanup();
    rec.totalSeconds = seconds();
    if (gStop) return fail(o, rec, kExitCancelled, "cancelled", "cancelled during the export");
    return fail(o, rec, kExitFailed, "export", "the export failed; see the log and stderr");
  }
  for (int f = 0; f < N; ++f) {
    const std::string from = tmpOut + "/" + outName(f), to = o.out + "/" + outName(f);
    if (std::rename(from.c_str(), to.c_str()) != 0) {
      const std::string e = std::strerror(errno);
      for (int g = 0; g < f; ++g) unlink((o.out + "/" + outName(g)).c_str());
      removeTree(tmpOut);
      cleanup();
      return fail(o, rec, kExitFailed, "export", "cannot move " + outName(f) + " into place: " + e);
    }
  }
  removeTree(tmpOut);
  const auto eb = exportResult.find("\"empty_frames\": ");
  if (eb != std::string::npos) rec.emptyFrames = exportResult.substr(eb + 16, exportResult.find(']', eb) - eb - 15);
  reapAll(60.0, socket);  // the resident server exits by itself after the Unload job
  cleanup();
  rec.totalSeconds = seconds();
  rec.state = "done", rec.exitCode = kExitDone;
  say("done: " + std::to_string(N) + " frames in " + fmt(rec.totalSeconds, 1) + " s");
  finish(o, rec);
  return kExitDone;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  std::string err;
  if (!parseArgs(argc, argv, o, err)) {
    say(err);
    out("ltxag error usage " + err);
    return kExitUsage;
  }
  if (o.help) {
    std::fputs(kHelp, stdout);
    return 0;
  }
  if (o.version) {
    out(std::string("ltxag-run ") + LTXAG_VERSION + " (git " + LTXAG_GIT + ")");
    return 0;
  }
  signal(SIGPIPE, SIG_IGN);
  struct sigaction sa {};
  sa.sa_handler = onSignal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGTERM, &sa, nullptr);
  sigaction(SIGINT, &sa, nullptr);
  if (o.estimate) return runEstimate(o);
#if defined(__linux__)
  prctl(PR_SET_CHILD_SUBREAPER, 1);  // job.py's resident server (own session) stays our descendant
#endif
  return runJob(o);
}
