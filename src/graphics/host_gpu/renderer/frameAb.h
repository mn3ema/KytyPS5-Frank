#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FRAMEAB_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FRAMEAB_H_

// v521 per-frame A/B (reviewers 11-30): KYTY_ITEM_PLAN_BLOCKS=N alternates an "off" and an "on" mode every N
// guest frames (on in odd blocks), so both sample the same scene. Used by the item plans (itemPlan.h), and
// by the sync-toggle modes when KYTY_SYNC_TOGGLE is set too (their on/off then follows these blocks instead
// of seconds). GPU busy time (KYTY_GPU_TIME) is split by the mode of the frame that recorded it.

#include "common/frameSkips.h"
#include "common/cachedGetenv.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::FrameAb {

inline uint64_t Blocks() {
	static const uint64_t n = [] {
		const char* v = KYTY_ENV("KYTY_ITEM_PLAN_BLOCKS");
		return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull;
	}();
	return n;
}
inline bool BlockOn(uint64_t flip) {
	return Blocks() != 0 && ((flip / Blocks()) & 1u) != 0;
}
// The mode of the frame being recorded now.
inline bool CurrentOn() {
	return BlockOn(Common::FrameSkips::g_guest_flips.load(std::memory_order_relaxed));
}
inline std::atomic<uint64_t> g_gpu_ns[2] {};

} // namespace Libs::Graphics::FrameAb

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FRAMEAB_H_ */
