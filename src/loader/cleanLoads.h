#ifndef EMULATOR_SRC_LOADER_CLEANLOADS_H_
#define EMULATOR_SRC_LOADER_CLEANLOADS_H_

#include <cstdint>

namespace Loader {

// w239, KYTY_CLEAN_LOADS: before the game's first instruction (cleanLoads.cpp).
void InstallCleanLoads(uint64_t base, uint64_t size);
// w244 (KYTY_AB=clean): while paused every replaced load reads the game's address and traps as before.
void PauseCleanLoads(bool pause) noexcept;

} // namespace Loader

#endif
