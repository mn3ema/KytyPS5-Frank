#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_WAITSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_WAITSTATS_H_

// v463 (X1), KYTY_WAIT_STATS=1 (diagnostic): every blocking wait for the GPU (MasterSemaphore
// Wait / WaitFor, by the caller's file:line) and every command buffer ended (Submit, by its
// KYTY_SUBMIT_REASON / default reason; waits that submit name their caller as the reason).
// Per 5 s, per site: calls per frame, ms per frame blocked, command buffers ended per frame;
// the GPU thread apart from other threads. Logged as [wait-sites].

#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "common/cachedGetenv.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <source_location>
#include <string>
#include <tuple>
#include <vector>

namespace Libs::Graphics::GpuWaitStats {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_WAIT_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

namespace Detail {

struct Stat {
	uint64_t calls = 0; // blocking waits
	uint64_t ns    = 0;
	uint64_t cbs   = 0; // command buffers ended
};

struct State {
	std::mutex                                                   mutex;
	std::map<std::tuple<std::string, bool>, Stat>                stats; // (site, gpu thread)
	std::map<std::pair<const char*, uint32_t>, std::string>      names;
	std::chrono::steady_clock::time_point                        last   = std::chrono::steady_clock::now();
	uint64_t                                                     frames = 0;
	uint64_t                                                     cbs_gpu = 0, cbs_other = 0;
};
inline State& Get() {
	static State state;
	return state;
}

inline std::string Base(const char* path) {
	const char* a = std::strrchr(path, '/');
	const char* b = std::strrchr(path, '\\');
	const char* s = a != nullptr && (b == nullptr || a > b) ? a : b;
	return s != nullptr ? s + 1 : path;
}

inline void PrintIfDue(State& s) {
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last < std::chrono::seconds(5)) return;
	s.last              = now;
	const uint64_t fnow = GpuTiming::Detail::g_frames.load(std::memory_order_relaxed);
	const double   f    = fnow > s.frames ? static_cast<double>(fnow - s.frames) : 1.0;
	s.frames            = fnow;
	std::vector<std::pair<std::tuple<std::string, bool>, Stat>> rows(s.stats.begin(), s.stats.end());
	double gpu_ms = 0.0, other_ms = 0.0;
	for (const auto& [k, v]: rows) (std::get<1>(k) ? gpu_ms : other_ms) += static_cast<double>(v.ns) / 1e6;
	std::fprintf(stderr,
	             "[wait-sites] 5 s: %.0f frames, command buffers ended %.1f/f (GPU thread %.1f, other %.1f), "
	             "blocked on the GPU %.2f ms/f (GPU thread) %.2f ms/f (other threads)\n",
	             f, static_cast<double>(s.cbs_gpu + s.cbs_other) / f, static_cast<double>(s.cbs_gpu) / f,
	             static_cast<double>(s.cbs_other) / f, gpu_ms / f, other_ms / f);
	std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
		const double x = static_cast<double>(a.second.ns) / 1e6 + static_cast<double>(a.second.cbs) * 0.01;
		const double y = static_cast<double>(b.second.ns) / 1e6 + static_cast<double>(b.second.cbs) * 0.01;
		return x > y;
	});
	size_t shown = 0;
	for (const auto& [k, v]: rows) {
		if (shown++ >= 16) break;
		std::fprintf(stderr, "[wait-sites]   %-6s %-48s waits %7.2f/f %7.3f ms/f  cb ended %6.2f/f\n",
		             std::get<1>(k) ? "gpu" : "other", std::get<0>(k).c_str(), static_cast<double>(v.calls) / f,
		             static_cast<double>(v.ns) / 1e6 / f, static_cast<double>(v.cbs) / f);
	}
	s.stats.clear();
	s.cbs_gpu = s.cbs_other = 0;
}

} // namespace Detail

// A persistent "file:line" for a call site (usable as a submit reason).
inline const char* SiteName(const std::source_location& site) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	auto&           name = s.names[{site.file_name(), site.line()}];
	if (name.empty()) name = Detail::Base(site.file_name()) + ":" + std::to_string(site.line());
	return name.c_str();
}

inline void NoteWait(const std::source_location& site, uint64_t ns, bool gpu_thread) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	auto&           name = s.names[{site.file_name(), site.line()}];
	if (name.empty()) name = Detail::Base(site.file_name()) + ":" + std::to_string(site.line());
	auto& st = s.stats[{name, gpu_thread}];
	st.calls++;
	st.ns += ns;
	Detail::PrintIfDue(s);
}

inline void NoteSubmit(const char* reason, bool gpu_thread) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	auto&           st = s.stats[{Detail::Base(reason != nullptr ? reason : "untagged"), gpu_thread}];
	st.cbs++;
	(gpu_thread ? s.cbs_gpu : s.cbs_other)++;
	Detail::PrintIfDue(s);
}

} // namespace Libs::Graphics::GpuWaitStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_WAITSTATS_H_
