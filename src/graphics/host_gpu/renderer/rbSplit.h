#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RBSPLIT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RBSPLIT_H_

// v475 diagnostics (KYTY_RB_SPLIT=1; Mac 11-28 "Go", readback item 1): a game thread's blocking
// readback wait (ReadMemory, the semaphore path; rb-lat site A) split in two: from the start of the
// wait until the waited tick has been handed to vkQueueSubmit (VkSubmittedTick, polled with
// yields: "pre-submit"), then until the GPU signals it ("GPU"). Also the GPU's backlog at the wait
// (waited tick - known GPU tick). [rb-split] every 5 s. With the switch on, the wait polls before
// it blocks (a guest thread spins instead of sleeping during pre-submit); off: one static bool load.

#include <algorithm>
#include "common/cachedGetenv.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace Libs::Graphics::RbSplit {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_RB_SPLIT");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

namespace Detail {
struct State {
	std::mutex            mutex;
	std::vector<uint32_t> pre_us, gpu_us, backlog;
	uint64_t              n = 0, pre_ns = 0, gpu_ns = 0, already_submitted = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static State s;
	return s;
}
inline uint32_t Pct(std::vector<uint32_t>& v, double p) {
	if (v.empty()) return 0;
	const auto k = static_cast<size_t>(p * static_cast<double>(v.size() - 1));
	std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
	return v[k];
}
} // namespace Detail

inline void Note(uint64_t pre_ns, uint64_t gpu_ns, uint64_t backlog, bool already_submitted, uint64_t frames_now) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	s.n++;
	s.pre_ns += pre_ns;
	s.gpu_ns += gpu_ns;
	s.already_submitted += already_submitted ? 1u : 0u;
	if (s.pre_us.size() < 200000u) {
		s.pre_us.push_back(static_cast<uint32_t>(pre_ns / 1000u));
		s.gpu_us.push_back(static_cast<uint32_t>(gpu_ns / 1000u));
		s.backlog.push_back(static_cast<uint32_t>(std::min<uint64_t>(backlog, 1u << 20u)));
	}
	static uint64_t frames_last = 0;
	const auto      now         = std::chrono::steady_clock::now();
	if (now - s.last < std::chrono::seconds(5)) return;
	s.last         = now;
	const double f = frames_now > frames_last ? static_cast<double>(frames_now - frames_last) : 1.0;
	frames_last    = frames_now;
	std::fprintf(stderr,
	             "[rb-split] 5 s: blocking readback waits %.2f/f, already submitted at the start %.0f %% | pre-submit "
	             "%.3f ms/f (p50 %u us, p90 %u) | GPU %.3f ms/f (p50 %u us, p90 %u) | backlog ticks p50 %u p90 %u\n",
	             static_cast<double>(s.n) / f, s.n != 0 ? 100.0 * static_cast<double>(s.already_submitted) / static_cast<double>(s.n) : 0.0,
	             static_cast<double>(s.pre_ns) / 1e6 / f, Detail::Pct(s.pre_us, 0.5), Detail::Pct(s.pre_us, 0.9),
	             static_cast<double>(s.gpu_ns) / 1e6 / f, Detail::Pct(s.gpu_us, 0.5), Detail::Pct(s.gpu_us, 0.9),
	             Detail::Pct(s.backlog, 0.5), Detail::Pct(s.backlog, 0.9));
	s.n = s.pre_ns = s.gpu_ns = s.already_submitted = 0;
	s.pre_us.clear();
	s.gpu_us.clear();
	s.backlog.clear();
}

} // namespace Libs::Graphics::RbSplit

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RBSPLIT_H_ */
