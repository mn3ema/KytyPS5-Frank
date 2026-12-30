#ifndef EMULATOR_SRC_COMMON_PROTECTSTATS_H_
#define EMULATOR_SRC_COMMON_PROTECTSTATS_H_

// v500 diagnostics (KYTY_BOOK_STATS=1): every VirtualProtect the emulator makes (Common::VirtualMemory::
// Protect), all threads: calls, bytes and time inside the call. Read by bookStats.h ([book]).

#include <atomic>
#include "common/cachedGetenv.h"
#include <cstdint>
#include <cstdlib>

namespace Common::ProtectStats {

inline bool Enabled() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_BOOK_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

inline std::atomic<uint64_t> g_calls {0};
inline std::atomic<uint64_t> g_bytes {0};
inline std::atomic<uint64_t> g_ns {0};
inline std::atomic<uint64_t> g_calls_gpu_thread {0}; // made while the caller said it is the GPU thread
inline thread_local bool     t_gpu_thread = false;

} // namespace Common::ProtectStats

#endif /* EMULATOR_SRC_COMMON_PROTECTSTATS_H_ */
