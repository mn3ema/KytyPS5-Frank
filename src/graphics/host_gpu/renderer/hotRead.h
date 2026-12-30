#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HOTREAD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HOTREAD_H_

// v474 diagnostics (KYTY_HOT_READ=1; reviewer lead "read-fault promotion", Opus 11-28): for guest
// readbacks of GPU-written pages (BufferCache::ReadMemory from a game thread), per 4 KB page:
//  - reads per GPU-write generation: did the GPU write the page again since this page's previous
//    readback? ("repeat" = no new GPU write since the previous readback of that page: the page was
//    re-protected and read back again for nothing new; a READONLY lift after the first readback
//    would remove exactly these);
//  - was the last GPU write of the page already complete when the readback started (the known GPU
//    tick, not refreshed, so slightly pessimistic)?
// GPU writes come from NoteGpuWriteTick (ranges over 256 pages are kept in a ring of 64 and
// checked at read time). [hot-read] every 10 s. Read-only; off: one load of a static bool per call.

#include <algorithm>
#include "common/cachedGetenv.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::HotRead {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_HOT_READ");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

namespace Detail {

struct Page {
	uint64_t write_gen   = 0; // GPU writes noted on this page
	uint64_t write_tick  = 0; // tick of the last one
	uint64_t read_gen    = 0; // write_gen at this page's previous readback (~0: none yet)
	bool     read_before = false;
	// this window
	uint32_t reads = 0, repeats = 0, complete = 0, writes = 0;
};
struct Large {
	uint64_t begin = 0, end = 0, tick = 0, seq = 0;
};
struct State {
	std::mutex                         mutex;
	std::unordered_map<uint64_t, Page> pages;
	std::vector<Large>                 large;
	uint64_t                           large_next = 0, seq = 0;
	uint64_t                           reads = 0, repeats = 0, complete = 0, no_write = 0, readbacks = 0;
	uint64_t                           writes = 0, large_writes = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static State s;
	return s;
}

inline void Report(State& s) {
	const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.last).count();
	const auto   pct  = [](uint64_t a, uint64_t b) { return b != 0 ? 100.0 * static_cast<double>(a) / static_cast<double>(b) : 0.0; };
	std::fprintf(stderr,
	             "[hot-read] %.1f s: readbacks %llu (%.0f/s), page reads %llu: repeat (no GPU write since the "
	             "page's previous readback) %.1f%%, GPU write already complete %.1f%%, page never GPU-written "
	             "%.1f%% | GPU write notes %llu (large %llu)\n",
	             secs, (unsigned long long)s.readbacks, static_cast<double>(s.readbacks) / std::max(secs, 0.001),
	             (unsigned long long)s.reads, pct(s.repeats, s.reads), pct(s.complete, s.reads - s.no_write),
	             pct(s.no_write, s.reads), (unsigned long long)s.writes, (unsigned long long)s.large_writes);
	std::vector<std::pair<uint64_t, const Page*>> top;
	for (const auto& [page, p]: s.pages) {
		if (p.reads != 0) top.emplace_back(page, &p);
	}
	std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second->reads > b.second->reads; });
	std::string text;
	for (size_t i = 0; i < top.size() && i < 12; i++) {
		const auto& p = *top[i].second;
		char        line[160];
		std::snprintf(line, sizeof(line), "\n[hot-read]   page 0x%012llx: reads %u, GPU writes %u, repeat %u, complete %u",
		              (unsigned long long)(top[i].first << 12u), p.reads, p.writes, p.repeats, p.complete);
		text += line;
	}
	std::fprintf(stderr, "[hot-read]   top pages by readbacks:%s\n", text.c_str());
	for (auto& [page, p]: s.pages) p.reads = p.repeats = p.complete = p.writes = 0;
	s.reads = s.repeats = s.complete = s.no_write = s.readbacks = s.writes = s.large_writes = 0;
	if (s.pages.size() > 1'000'000u) s.pages.clear(); // bound memory; generations restart
	s.last = std::chrono::steady_clock::now();
}

} // namespace Detail

// GPU thread: the GPU will write [vaddr, vaddr + size) at tick.
inline void NoteWrite(uint64_t vaddr, uint64_t size, uint64_t tick) {
	if (!Enabled() || size == 0) return;
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	s.writes++;
	const uint64_t first = vaddr >> 12u, last = (vaddr + size - 1) >> 12u;
	if (last - first >= 256u) {
		s.large_writes++;
		const Detail::Large l {vaddr, vaddr + size, tick, ++s.seq};
		if (s.large.size() < 64u) {
			s.large.push_back(l);
		} else {
			s.large[s.large_next++ % 64u] = l;
		}
		return;
	}
	for (uint64_t page = first; page <= last; page++) {
		auto& p = s.pages[page];
		p.write_gen++;
		p.write_tick = tick;
		p.writes++;
	}
}

// Game thread, at the start of a readback of [vaddr, vaddr + size); is_free(tick) says whether a
// tick is known complete.
template <typename IsFree>
inline void NoteRead(uint64_t vaddr, uint64_t size, IsFree&& is_free) {
	if (!Enabled() || size == 0) return;
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	s.readbacks++;
	const uint64_t first = vaddr >> 12u, last = (vaddr + size - 1) >> 12u;
	for (uint64_t page = first; page <= last && page - first < 256u; page++) {
		auto& p = s.pages[page];
		// Large writes covering this page count as a generation (by their sequence number).
		uint64_t gen = p.write_gen, tick = p.write_tick;
		for (const auto& l: s.large) {
			if ((page << 12u) < l.end && ((page + 1) << 12u) > l.begin) {
				gen += l.seq << 20u;
				tick = std::max(tick, l.tick);
			}
		}
		s.reads++;
		p.reads++;
		if (gen == 0) {
			s.no_write++;
		} else if (is_free(tick)) {
			s.complete++;
			p.complete++;
		}
		if (p.read_before && p.read_gen == gen) {
			s.repeats++;
			p.repeats++;
		}
		p.read_before = true;
		p.read_gen    = gen;
	}
	if (std::chrono::steady_clock::now() - s.last >= std::chrono::seconds(10)) Detail::Report(s);
}

} // namespace Libs::Graphics::HotRead

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HOTREAD_H_ */
