#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIVEKNOBS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIVEKNOBS_H_

#include "common/cachedGetenv.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

// w178, KYTY_LIVE_FILE=<path> (diagnostics): a small text file read again whenever it changes, so that one session with a
// fault on screen can try several settings: "wipe <mode>" (KYTY_DIRECT_WIPE), "alias <0|1>" (KYTY_ALIAS_REFRESH),
// "trace <hex address>" (KYTY_IMG_TRACE), "list <n>" (a new n lists the images in the cache once). Missing: the env's value.
namespace Libs::Graphics::LiveKnobs {

inline std::atomic<int>      g_wipe {-1};
inline std::atomic<int>      g_alias {-1};
inline std::atomic<int>      g_layout {-1}; // w181: "layout <0|1>" (KYTY_LEVEL_LAYOUT)
inline std::atomic<uint64_t> g_trace {0};
inline std::atomic<uint32_t> g_list {0};

inline void Poll() {
	static const char* path = KYTY_ENV("KYTY_LIVE_FILE");
	if (path == nullptr) {
		return;
	}
	static std::atomic<int64_t> next {0};
	const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
	auto       due = next.load(std::memory_order_relaxed);
	if (now < due || !next.compare_exchange_strong(due, now + 100)) {
		return;
	}
	static std::filesystem::file_time_type seen {};
	std::error_code                        error;
	const auto                             stamp = std::filesystem::last_write_time(path, error);
	if (error || stamp == seen) {
		return;
	}
	seen       = stamp;
	FILE* file = std::fopen(path, "rb");
	if (file == nullptr) {
		return;
	}
	int      wipe = -1, alias = -1, layout = -1;
	uint64_t trace = 0;
	uint32_t list  = g_list.load();
	char     name[32], value[64];
	while (std::fscanf(file, "%31s %63s", name, value) == 2) {
		if (std::strcmp(name, "wipe") == 0) wipe = std::atoi(value);
		if (std::strcmp(name, "alias") == 0) alias = std::atoi(value);
		if (std::strcmp(name, "layout") == 0) layout = std::atoi(value);
		if (std::strcmp(name, "trace") == 0) trace = std::strtoull(value, nullptr, 16);
		if (std::strcmp(name, "list") == 0) list = static_cast<uint32_t>(std::atoi(value));
	}
	std::fclose(file);
	g_wipe  = wipe;
	g_alias = alias;
	g_layout = layout;
	g_trace = trace;
	g_list  = list;
	std::fprintf(stderr, "[live-knobs] wipe %d alias %d layout %d trace %llx list %u\n", wipe, alias, layout, static_cast<unsigned long long>(trace), list);
}

} // namespace Libs::Graphics::LiveKnobs

#endif
