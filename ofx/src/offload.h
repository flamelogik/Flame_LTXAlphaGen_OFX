// Weight offload (decision 82) and the diagnostic memory simulation. Pure, no OFX.
// Offload streams the transformer blocks through two GPU slots (upstream LTX-2 OffloadMode):
// RAM = all blocks pinned in host memory (upstream CPU), Disk = read from the model file on
// demand through a few pinned slots (upstream DISK). CUDA and fp8 only.
#pragma once

#include <string>

#include "platform.h"
#include "user_config.h"

namespace ltxag {

enum class Offload { Off = 0, Ram = 1, Disk = 2 };
constexpr int kOffloadModes = 3;
extern const char* const kOffloadNames[kOffloadModes];  // UI: Off, RAM, Disk (setups store the index)
const char* offloadArg(Offload o);                      // manifest / worker: off, ram, disk

// Host memory a run needs while the worker runs (decision 82). Pinned memory cannot be swapped,
// so this is checked against what is available now, before staging adds its frames.
struct RamNeed {
  double gb = 0.0;         // total
  double pinnedGB = 0.0;   // offload buffers (RAM: every block; Disk: a few slots)
  double workerGB = 0.0;   // the worker's other resident memory
  double stagingGB = 0.0;  // staged frames + chunk results in the staging folder (/dev/shm)
  double reserveGB = 0.0;  // left for Flame
};
// frames x width x height: the staged crop; totalRamGB sizes the reserve for Flame.
RamNeed estimateHostRam(Offload o, int frames, int width, int height, double totalRamGB);

// Diagnostics (decision 82, not for end users): $<env> if set, else the user-config key, else 0.
double simSetting(const char* env, const UserConfig& cfg, const char* key);
// The card / machine as if it had `simGB` in total: what others already use stays used. 0 = real.
// Without real GPU numbers the simulated card is empty (lets tests run on machines without a GPU).
VramInfo simulateVram(const VramInfo& real, double simGB);
HostRam simulateRam(const HostRam& real, double simGB);

}  // namespace ltxag
