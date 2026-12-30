#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_P3BPROBE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_P3BPROBE_H_

// v483 (KYTY_P3B diagnostics; P3c design input, Mac 11-29): while the P3b worker records an item, every
// CpuCost phase it enters is counted by name, and its time measured. The phases that mutate shared state
// (buffer creation, uploads, MarkGpuWritten, page watchers, image creation/uploads, descriptor allocation)
// say what a worker must hand back to the GPU thread to run without the renderer mutex; the time per phase
// says where the worker's time goes. Printed with [p3b].

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <atomic>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::P3bProbe {

struct Entry {
	uint64_t count = 0, ns = 0;
};
struct Thread {
	bool                                       on = false;
	std::unordered_map<const char*, Entry>     phases;
	const char*                                stack[32] {};
	uint64_t                                   start[32] {};
	uint32_t                                   depth = 0;
	uint64_t                                   items = 0;
};
// Set by the first ItemBegin of any thread; until then Push/Pop return before touching T().
inline std::atomic<bool> g_any_item {false};
inline Thread& T() {
	static thread_local Thread t;
	return t;
}
inline uint64_t Ns() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
inline void Push(const char* name) {
	if (!g_any_item.load(std::memory_order_relaxed)) return;
	auto& t = T();
	if (!t.on) return;
	if (t.depth < 32) {
		t.stack[t.depth] = name;
		t.start[t.depth] = Ns();
	}
	t.depth++;
}
inline void Pop() {
	if (!g_any_item.load(std::memory_order_relaxed)) return;
	auto& t = T();
	if (!t.on || t.depth == 0) return;
	t.depth--;
	if (t.depth < 32) {
		auto& e = t.phases[t.stack[t.depth]];
		e.count++;
		e.ns += Ns() - t.start[t.depth];
	}
}
inline void ItemBegin() {
	g_any_item.store(true, std::memory_order_relaxed);
	auto& t = T();
	t.on    = true;
	t.depth = 0;
	t.items++;
}
inline void ItemEnd() {
	T().on = false;
}
// Worker thread, after a batch: a snapshot for the report (taken under the given mutex by the caller).
inline std::string TakeReport() {
	auto& t = T();
	std::vector<std::pair<const char*, Entry>> list(t.phases.begin(), t.phases.end());
	std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
	std::string out;
	char        line[256];
	const double items = static_cast<double>(std::max<uint64_t>(t.items, 1));
	std::snprintf(line, sizeof(line), "[p3b]   worker items %llu; phases inclusive (per item: count, us):",
	              (unsigned long long)t.items);
	out += line;
	for (size_t i = 0; i < list.size() && i < 24; i++) {
		std::snprintf(line, sizeof(line), "\n[p3b]     %-34s %6.2f x %7.2f us", list[i].first,
		              static_cast<double>(list[i].second.count) / items,
		              static_cast<double>(list[i].second.ns) / 1000.0 / items);
		out += line;
	}
	t.phases.clear();
	t.items = 0;
	return out;
}

} // namespace Libs::Graphics::P3bProbe

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_P3BPROBE_H_ */
