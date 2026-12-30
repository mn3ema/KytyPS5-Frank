#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BIGTOUCH_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BIGTOUCH_H_

// v472 diagnostics (KYTY_BIG_TOUCH=1; VRAM survey item 1, Mac 11-28): for every buffer-cache
// buffer of 1 GB or more (the walk has one of 2,736 MB at guest 0x1210000000), which 64 KB blocks
// are touched: bound by a draw / dispatch (BufferCache::Obtain* and PrepareTableRead), written by
// the GPU (NoteGpuWriteTick), uploaded from the CPU (UploadCopies), read back by a guest thread
// (ReadMemory). Per 60 s window and cumulatively since the buffer was first seen, as [big-touch]:
// the memory a lazy-resident version of the buffer (memory per 64 KB block on first touch) would
// need. Read-only; off: one load of a static bool per call.

#include <bit>
#include "common/cachedGetenv.h"
#include <algorithm>
#include <map>
#include <string>
#include <source_location>
#include <utility>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace Libs::Graphics::BigTouch {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_BIG_TOUCH");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

enum Kind : int { Bound = 0, Written = 1, Uploaded = 2, Readback = 3, KindCount = 4 };

namespace Detail {

constexpr uint64_t BlockShift = 16; // 64 KB
constexpr uint64_t MinSize    = 1ull << 30u;

struct Big {
	uint64_t              begin = 0, end = 0;
	std::vector<uint64_t> window[KindCount];
	std::vector<uint64_t> any_window, ever;
	uint32_t              windows = 0;
	std::vector<uint8_t>  windows_touched; // per block: in how many windows it was touched (cap 255)
};
struct State {
	// v473 (B4): bindings of >= 512 MB, by call site line and shader, per 60 s window.
	std::map<std::pair<uint32_t, uint64_t>, uint64_t> whole;
	// v475: per shader, the (offset from the buffer's start, size) of its whole-range bindings.
	std::map<uint64_t, std::map<std::pair<uint64_t, uint64_t>, uint64_t>> whole_ranges;
	std::mutex                            mutex;
	std::vector<Big>                      bigs;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static State s;
	return s;
}
inline void Mark(std::vector<uint64_t>& bits, uint64_t first, uint64_t last) {
	for (uint64_t b = first; b <= last; b++) bits[b >> 6u] |= 1ull << (b & 63u);
}
inline uint64_t Count(const std::vector<uint64_t>& bits) {
	uint64_t n = 0;
	for (const auto w: bits) n += static_cast<uint64_t>(std::popcount(w));
	return n;
}
inline void Report(State& s) {
	for (auto& big: s.bigs) {
		const uint64_t blocks = (big.end - big.begin) >> BlockShift;
		big.windows++;
		for (uint64_t b = 0; b < blocks; b++) {
			if ((big.any_window[b >> 6u] >> (b & 63u)) & 1u) {
				if (big.windows_touched[b] < 255u) big.windows_touched[b]++;
			}
		}
		uint64_t every = 0, half = 0;
		for (uint64_t b = 0; b < blocks; b++) {
			every += big.windows_touched[b] == big.windows ? 1u : 0u;
			half += big.windows_touched[b] * 2u >= big.windows && big.windows_touched[b] != 0 ? 1u : 0u;
		}
		const auto mb = [](uint64_t n) { return static_cast<double>(n << BlockShift) / (1024.0 * 1024.0); };
		std::fprintf(stderr,
		             "[big-touch] 60 s, buffer guest 0x%llx %.0f MB: touched this window %.0f MB (bound %.0f, "
		             "GPU-written %.0f, uploaded %.0f, read back %.0f) | since first seen (%u windows): ever %.0f MB, "
		             "in every window %.0f MB, in at least half %.0f MB\n",
		             (unsigned long long)big.begin, mb(blocks), mb(Count(big.any_window)), mb(Count(big.window[Bound])),
		             mb(Count(big.window[Written])), mb(Count(big.window[Uploaded])),
		             mb(Count(big.window[Readback])), big.windows, mb(Count(big.ever)), mb(every), mb(half));
		for (const auto& [key, n]: s.whole) {
			std::fprintf(stderr, "[big-touch]   whole-range binding: bufferCache.cpp line %u, shader %016llx: %llu times\n",
			             key.first, (unsigned long long)key.second, (unsigned long long)n);
		}
		for (const auto& [shader, ranges]: s.whole_ranges) {
			std::vector<std::pair<uint64_t, std::pair<uint64_t, uint64_t>>> list;
			for (const auto& [r, n]: ranges) list.emplace_back(n, r);
			std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
			std::string text;
			for (size_t i = 0; i < list.size() && i < 4; i++) {
				char item[96];
				std::snprintf(item, sizeof(item), " +0x%llx size 0x%llx: %llu;", (unsigned long long)list[i].second.first,
				              (unsigned long long)list[i].second.second, (unsigned long long)list[i].first);
				text += item;
			}
			std::fprintf(stderr, "[big-touch]   whole-range shader %016llx, %zu distinct ranges:%s\n",
			             (unsigned long long)shader, ranges.size(), text.c_str());
		}
		for (auto& w: big.window) std::fill(w.begin(), w.end(), 0ull);
		std::fill(big.any_window.begin(), big.any_window.end(), 0ull);
	}
	s.whole.clear();
	s.whole_ranges.clear();
}
inline void NoteRange(State& s, uint64_t vaddr, uint64_t size, Kind kind) {
	if (size == 0) size = 1;
	for (auto& big: s.bigs) {
		if (vaddr >= big.end || vaddr + size <= big.begin) continue;
		const uint64_t lo    = std::max(vaddr, big.begin) - big.begin;
		const uint64_t hi    = std::min(vaddr + size, big.end) - big.begin - 1;
		const uint64_t first = lo >> BlockShift, last = hi >> BlockShift;
		Mark(big.window[kind], first, last);
		Mark(big.any_window, first, last);
		Mark(big.ever, first, last);
	}
}

} // namespace Detail

// A binding (or table read) of [vaddr, vaddr + size) in a buffer at [buffer_begin, +buffer_size).
inline void NoteBound(uint64_t buffer_begin, uint64_t buffer_size, uint64_t vaddr, uint64_t size,
                      uint64_t shader = 0, std::source_location site = std::source_location::current()) {
	if (!Enabled() || buffer_size < Detail::MinSize) return;
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	bool            known = false;
	for (const auto& big: s.bigs) known = known || big.begin == buffer_begin;
	if (!known) {
		Detail::Big big;
		big.begin                 = buffer_begin;
		big.end                   = buffer_begin + buffer_size;
		const uint64_t blocks     = (buffer_size + (1ull << Detail::BlockShift) - 1) >> Detail::BlockShift;
		const size_t   words      = static_cast<size_t>((blocks + 63u) / 64u);
		for (auto& w: big.window) w.assign(words, 0ull);
		big.any_window.assign(words, 0ull);
		big.ever.assign(words, 0ull);
		big.windows_touched.assign(static_cast<size_t>(blocks), 0u);
		big.end = buffer_begin + (blocks << Detail::BlockShift);
		s.bigs.push_back(std::move(big));
		std::fprintf(stderr, "[big-touch] tracking buffer guest 0x%llx, %llu MB\n", (unsigned long long)buffer_begin,
		             (unsigned long long)(buffer_size >> 20u));
	}
	if (size >= (512ull << 20u)) { // v473 (B4): whole-range bindings counted apart, not as "bound"
		s.whole[{static_cast<uint32_t>(site.line()), shader}]++;
		auto& ranges = s.whole_ranges[shader];
		if (ranges.size() < 64u || ranges.contains({vaddr - buffer_begin, size})) ranges[{vaddr - buffer_begin, size}]++;
	} else {
		Detail::NoteRange(s, vaddr, size, Bound);
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last >= std::chrono::seconds(60)) {
		s.last = now;
		Detail::Report(s);
	}
}

// GPU writes, CPU uploads, guest readbacks: by guest address (only tracked big buffers count).
inline void NoteAddress(uint64_t vaddr, uint64_t size, Kind kind) {
	if (!Enabled()) return;
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	if (s.bigs.empty()) return;
	Detail::NoteRange(s, vaddr, size, kind);
}

} // namespace Libs::Graphics::BigTouch

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BIGTOUCH_H_ */
