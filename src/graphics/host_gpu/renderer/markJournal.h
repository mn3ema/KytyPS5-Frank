#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MARKJOURNAL_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MARKJOURNAL_H_

// v502 check-only (KYTY_MARK_JOURNAL=1; step 1 of batching the GPU-write marks, GPT 11-29: "first build an
// ordered shadow journal and prove what can be coalesced"). Nothing changes. If the marks of a PM4 slice
// were held back and applied at the slice end (merged), every query of the GPU-dirty set that overlaps a
// mark already made in the same slice would need the held-back marks applied first. This counts:
// - marks per second and the merged intervals per slice (the coalescing a deferral could do);
// - GPU-thread queries of the GPU-dirty set (BufferCache's RangeSet read hook), and how many overlap a
//   mark of the current slice (those would force a flush of the held-back marks);
// - queries from other threads (fault handlers, readbacks), and how many touch a page marked in the
//   current slice (those would have to see held-back marks too).
// [mark-journal] every 10 s.

#include <algorithm>
#include "common/cachedGetenv.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <utility>
#include <vector>

namespace Libs::Graphics::MarkJournal {

inline bool Enabled() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_MARK_JOURNAL");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

namespace Detail {
inline constexpr uint32_t Slots = 1u << 16u;
struct Shared {
	std::atomic<uint32_t>        slice {1};
	std::atomic<uint32_t>        big_slice {0}; // a mark too large to stamp page by page
	std::atomic<uint32_t>        page_slice[Slots] {};
	std::atomic<std::thread::id> gpu_thread {};
	std::atomic<uint64_t>        other_queries {0}, other_hits {0};
};
inline Shared& G() {
	static Shared s;
	return s;
}
inline uint32_t Slot(uint64_t page) {
	return static_cast<uint32_t>((page * 0x9e3779b97f4a7c15ull) >> 48u) & (Slots - 1u);
}
inline constexpr int History = 8; // R0 (v503): the previous slices kept for the distance census
struct Local {
	std::vector<std::pair<uint64_t, uint64_t>> ranges; // this slice's marks [begin, end)
	// R0: merged, sorted marks of the previous slices (prev[0] = the last one).
	std::vector<std::pair<uint64_t, uint64_t>> prev[History];
	uint32_t slice_dist_mask = 0; // bit d: a query of this slice overlapped marks of the slice d back
	uint64_t dist_hits[History + 1] {};
	uint64_t fail_k[4] {}; // slices with a dependency within 1, 2, 4, 8 slices back
	uint64_t marks = 0, merged = 0, slices = 0, queries = 0, hits = 0, overflow = 0;
	int      in_mark = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline Local& L() {
	static thread_local Local l;
	return l;
}
inline uint64_t Merged(std::vector<std::pair<uint64_t, uint64_t>>& r) {
	if (r.empty()) return 0;
	std::sort(r.begin(), r.end());
	size_t w = 0;
	for (size_t i = 1; i < r.size(); i++) {
		if (r[i].first > r[w].second) {
			r[++w] = r[i];
		} else {
			r[w].second = std::max(r[w].second, r[i].second);
		}
	}
	r.resize(w + 1); // merged in place (sorted, disjoint)
	return r.size();
}
inline bool OverlapsSorted(const std::vector<std::pair<uint64_t, uint64_t>>& r, uint64_t b, uint64_t e) {
	auto it = std::upper_bound(r.begin(), r.end(), std::make_pair(b, UINT64_MAX));
	if (it != r.begin() && std::prev(it)->second > b) return true;
	return it != r.end() && it->first < e;
}
} // namespace Detail

// MarkGpuWritten (the GPU thread). Queries made while marking are not counted.
class MarkScope {
public:
	MarkScope(uint64_t vaddr, uint64_t size) {
		if (!Enabled() || size == 0) return;
		auto& l = Detail::L();
		auto& g = Detail::G();
		m_on    = true;
		l.in_mark++;
		g.gpu_thread.store(std::this_thread::get_id(), std::memory_order_relaxed);
		l.marks++;
		l.ranges.emplace_back(vaddr, vaddr + size);
		const uint32_t slice = g.slice.load(std::memory_order_relaxed);
		const uint64_t first = vaddr >> 12u, last = (vaddr + size - 1) >> 12u;
		if (last - first >= 64) {
			g.big_slice.store(slice, std::memory_order_relaxed);
		} else {
			for (uint64_t p = first; p <= last; p++) g.page_slice[Detail::Slot(p)].store(slice, std::memory_order_relaxed);
		}
	}
	~MarkScope() {
		if (m_on) Detail::L().in_mark--;
	}

private:
	bool m_on = false;
};

// RangeSet read hook of the GPU-dirty set (any thread).
inline void NoteQuery(uint64_t address, uint64_t size) {
	if (!Enabled() || size == 0) return;
	auto& g = Detail::G();
	auto& l = Detail::L();
	if (std::this_thread::get_id() == g.gpu_thread.load(std::memory_order_relaxed)) {
		if (l.in_mark != 0) return;
		l.queries++;
		if (l.ranges.size() > 2048) {
			l.overflow++;
			return;
		}
		const uint64_t end = address + size;
		bool           here = false;
		for (const auto& [b, e]: l.ranges) {
			if (b < end && address < e) {
				l.hits++;
				here = true;
				break;
			}
		}
		// R0: the nearest earlier slice whose marks this query overlaps.
		int dist = here ? 0 : -1;
		for (int d = 0; d < Detail::History && dist < 0; d++) {
			if (Detail::OverlapsSorted(l.prev[d], address, end)) dist = d + 1;
		}
		if (dist >= 0) {
			l.dist_hits[dist]++;
			l.slice_dist_mask |= 1u << static_cast<uint32_t>(dist);
		}
		return;
	}
	g.other_queries.fetch_add(1, std::memory_order_relaxed);
	const uint32_t slice = g.slice.load(std::memory_order_relaxed);
	bool           hit   = g.big_slice.load(std::memory_order_relaxed) == slice;
	const uint64_t first = address >> 12u, last = (address + size - 1) >> 12u;
	for (uint64_t p = first; !hit && p <= last && p - first < 64; p++) {
		hit = g.page_slice[Detail::Slot(p)].load(std::memory_order_relaxed) == slice;
	}
	if (hit) g.other_hits.fetch_add(1, std::memory_order_relaxed);
}

// A PM4 slice ended (the GPU thread).
inline void CutSlice() {
	if (!Enabled()) return;
	auto& l = Detail::L();
	auto& g = Detail::G();
	l.slices++;
	{
		const uint32_t m = l.slice_dist_mask;
		const uint32_t lim[4] = {1, 2, 4, 8};
		for (int k = 0; k < 4; k++) {
			if ((m & (((1u << (lim[k] + 1u)) - 1u) & ~1u)) != 0) l.fail_k[k]++;
		}
		l.slice_dist_mask = 0;
	}
	l.merged += Detail::Merged(l.ranges);
	for (int d = Detail::History - 1; d > 0; d--) l.prev[d].swap(l.prev[d - 1]);
	l.prev[0].swap(l.ranges);
	l.ranges.clear();
	g.slice.fetch_add(1, std::memory_order_relaxed);
	const auto now = std::chrono::steady_clock::now();
	if (now - l.last < std::chrono::seconds(10)) return;
	const double secs = std::chrono::duration<double>(now - l.last).count();
	const auto   per  = [&](uint64_t v) { return static_cast<double>(v) / std::max(secs, 0.001); };
	std::fprintf(stderr,
	             "[mark-journal] %.1f s: marks %.0f/s in %.0f slices/s, merged per slice to %.0f/s | GPU-thread "
	             "queries %.0f/s, overlapping a mark of the same slice %.0f/s (journal too long %.0f/s) | other "
	             "threads' queries %.0f/s, on a page marked in the current slice %.0f/s\n",
	             secs, per(l.marks), per(l.slices), per(l.merged), per(l.queries), per(l.hits), per(l.overflow),
	             per(g.other_queries.exchange(0)), per(g.other_hits.exchange(0)));
	std::fprintf(stderr,
	             "[mark-journal] R0: GPU-thread queries overlapping marks of the slice d back, d=0..8: %.0f %.0f "
	             "%.0f %.0f %.0f %.0f %.0f %.0f %.0f /s | slices depending on the previous 1 / 2 / 4 / 8 slices: "
	             "%.1f %% / %.1f %% / %.1f %% / %.1f %%\n",
	             per(l.dist_hits[0]), per(l.dist_hits[1]), per(l.dist_hits[2]), per(l.dist_hits[3]),
	             per(l.dist_hits[4]), per(l.dist_hits[5]), per(l.dist_hits[6]), per(l.dist_hits[7]),
	             per(l.dist_hits[8]), 100.0 * static_cast<double>(l.fail_k[0]) / std::max<uint64_t>(l.slices, 1),
	             100.0 * static_cast<double>(l.fail_k[1]) / std::max<uint64_t>(l.slices, 1),
	             100.0 * static_cast<double>(l.fail_k[2]) / std::max<uint64_t>(l.slices, 1),
	             100.0 * static_cast<double>(l.fail_k[3]) / std::max<uint64_t>(l.slices, 1));
	for (auto& v: l.dist_hits) v = 0;
	for (auto& v: l.fail_k) v = 0;
	l.marks = l.merged = l.slices = l.queries = l.hits = l.overflow = 0;
	l.last                                                          = now;
}

} // namespace Libs::Graphics::MarkJournal

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MARKJOURNAL_H_ */
