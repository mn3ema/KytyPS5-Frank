#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SEGCENSUS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SEGCENSUS_H_

// v504 R0b check-only census (KYTY_SEG_CENSUS=1; Mac 11-30 "start the rewrite", reviewers' 11-30 replies:
// "broaden R0"). Nothing changes. Measures, on the GPU thread, what Argon's refined design would have to
// validate per item and what it would have to resolve at commit:
// - per DrawPrep take: how many PM4 slices back the newest change of GPU-dirty / downloading state on any
//   page of the item's ReadSet was (cleanStamp.h Census tables), and whether the ReadSet still validated;
//   items and slices that a worker running 1 / 2 / 4 / 8 slices ahead would have to re-run;
// - uploads: buffer-cache copy uploads, how many of them had to end a render pass, stream-shortcut uses,
//   obtains;
// - topology: buffer creations, joins, image insertions, unregistrations, refreshes; slices with any;
// - GPU-thread wall time per slice (the work a whole-slice re-run would throw away).
// [seg-census] every 10 s.

#include "graphics/host_gpu/renderer/cleanStamp.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace Libs::Graphics::SegCensus {

inline bool Enabled() {
	return CleanStamp::Census::Enabled();
}

enum class Topo { BufferCreate, BufferJoin, ImageInsert, ImageUnregister, ImageRefresh, Count };

namespace Detail {
// v505: GPU-write marks of the current slice with the item index they followed, and merged marks of
// the previous 8 slices, to find the nearest earlier mark that overlaps an item's ReadSet bytes.
struct Mark {
	uint64_t begin, end;
	uint32_t item;
};
inline constexpr int    Back      = 8;
inline constexpr size_t MaxMarks  = 4096;
inline constexpr int    ItemBkts  = 6; // 1, 2-4, 5-16, 17-64, 65-256, 257+ items back (same slice)
inline constexpr int    SliceBkts = 4; // 1, 2, 3-4, 5-8 slices back
inline constexpr int Ks = 4; // 1, 2, 4, 8 slices ahead
inline constexpr uint32_t K[Ks] = {1, 2, 4, 8};
struct State {
	// items
	uint64_t items = 0, invalid = 0, no_pages = 0;
	uint64_t dist[11] {}; // 0..8 slices back, 9: older, 10: never changed
	uint64_t item_fail_k[Ks] {};
	uint64_t invalid_recent = 0; // invalid with a change within 8 slices (else: CPU write or older)
	// v505 byte-level
	std::vector<Mark>                          marks;
	std::vector<std::pair<uint64_t, uint64_t>> prev[Back];
	uint32_t                                   item_in_slice = 0;
	uint64_t mark_overflow = 0, byte_none = 0, byte_item[ItemBkts] {}, byte_slice[SliceBkts] {};
	uint64_t byte_invalid_none = 0;
	uint64_t refresh_calls = 0;
	// uploads
	uint64_t copies = 0, copies_in_pass = 0, stream = 0, obtains = 0;
	// topology
	uint64_t topo[static_cast<int>(Topo::Count)] {};
	uint64_t global_bumps_seen = 0;
	// slices
	uint64_t slices = 0, slice_fail_k[Ks] {}, slices_topo = 0;
	uint64_t slice_ns = 0, slice_ns_fail_k[Ks] {};
	uint32_t cur_mask = 0; // bit k: an item of this slice fails at K[k]
	bool     cur_topo = false;
	uint32_t last_global = 0;
	std::chrono::steady_clock::time_point slice_begin = std::chrono::steady_clock::now();
	std::chrono::steady_clock::time_point last        = std::chrono::steady_clock::now();
	std::chrono::nanoseconds              slice_hist[6] {}; // <0.25, <0.5, <1, <2, <4, >=4 ms (time)
	uint64_t                              slice_hist_n[6] {};
};
inline State& S() {
	static thread_local State s;
	return s;
}
} // namespace Detail

// DrawPrep take on the GPU thread. `newest_change`: the newest Census slice over the ReadSet's pages
// (0 if none changed), `pages`: how many pages were noted, `valid`: ReadSet::Validate's answer.
inline bool OverlapsSorted(const std::vector<std::pair<uint64_t, uint64_t>>& r, uint64_t b, uint64_t e) {
	auto it = std::upper_bound(r.begin(), r.end(), std::make_pair(b, UINT64_MAX));
	if (it != r.begin() && std::prev(it)->second > b) return true;
	return it != r.end() && it->first < e;
}

// v505: the ReadSet's byte ranges against GPU-write marks (call before NoteItem).
template <class ReadSetT>
inline void NoteItemBytes(const ReadSetT& reads, bool valid) {
	if (!Enabled()) return;
	auto&    s    = Detail::S();
	uint32_t near_items = UINT32_MAX; // items back in this slice
	int      back = -1;         // slices back
	if (s.marks.size() >= Detail::MaxMarks) s.mark_overflow++;
	reads.ForEachRange([&](uint64_t b, uint64_t size) {
		const uint64_t e = b + size;
		for (const auto& m: s.marks) {
			if (m.begin < e && b < m.end) near_items = std::min(near_items, s.item_in_slice - m.item);
		}
		if (near_items != UINT32_MAX) return;
		for (int d = 0; d < Detail::Back; d++) {
			if (back >= 0 && d + 1 >= back) break;
			if (OverlapsSorted(s.prev[d], b, e)) {
				back = d + 1;
				break;
			}
		}
	});
	if (near_items != UINT32_MAX) {
		const uint32_t n = near_items;
		const int      b = n <= 1 ? 0 : n <= 4 ? 1 : n <= 16 ? 2 : n <= 64 ? 3 : n <= 256 ? 4 : 5;
		s.byte_item[b]++;
	} else if (back >= 0) {
		s.byte_slice[back <= 1 ? 0 : back == 2 ? 1 : back <= 4 ? 2 : 3]++;
	} else {
		s.byte_none++;
		if (!valid) s.byte_invalid_none++;
	}
}
inline void NoteMark(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0) return;
	auto& s = Detail::S();
	if (s.marks.size() < Detail::MaxMarks) s.marks.push_back({vaddr, vaddr + size, s.item_in_slice});
}
inline void NoteRefreshCall() {
	if (Enabled()) Detail::S().refresh_calls++;
}

inline void NoteItem(uint32_t newest_change, size_t pages, bool valid) {
	if (!Enabled()) return;
	auto&          s     = Detail::S();
	s.item_in_slice++;
	const uint32_t slice = CleanStamp::Census::Get().slice.load(std::memory_order_relaxed);
	s.items++;
	if (!valid) s.invalid++;
	if (pages == 0) s.no_pages++;
	int bucket = 10;
	if (newest_change != 0) {
		const uint32_t d = slice - newest_change;
		bucket           = d <= 8 ? static_cast<int>(d) : 9;
		// d slices back: a worker running k slices ahead read the page before the change when d < k.
		for (int k = 0; k < Detail::Ks; k++) {
			if (d < Detail::K[k]) {
				s.item_fail_k[k]++;
				s.cur_mask |= 1u << static_cast<uint32_t>(k);
			}
		}
		if (!valid && d <= 8) s.invalid_recent++;
	}
	s.dist[bucket]++;
}

inline void NoteCopy(bool in_pass) {
	if (!Enabled()) return;
	auto& s = Detail::S();
	s.copies++;
	if (in_pass) s.copies_in_pass++;
}
inline void NoteStream() {
	if (Enabled()) Detail::S().stream++;
}
inline void NoteObtain() {
	if (Enabled()) Detail::S().obtains++;
}
inline void NoteTopo(Topo what) {
	if (!Enabled()) return;
	auto& s = Detail::S();
	s.topo[static_cast<int>(what)]++;
	s.cur_topo = true;
}

// A PM4 slice ended (GPU thread): advances the Census slice.
inline void CutSlice() {
	if (!Enabled()) return;
	auto&      s   = Detail::S();
	auto&      t   = CleanStamp::Census::Get();
	const auto now = std::chrono::steady_clock::now();
	const auto ns  = std::chrono::duration_cast<std::chrono::nanoseconds>(now - s.slice_begin);
	s.slice_begin  = now;
	s.slices++;
	s.slice_ns += static_cast<uint64_t>(ns.count());
	for (int k = 0; k < Detail::Ks; k++) {
		if ((s.cur_mask & (1u << static_cast<uint32_t>(k))) != 0) {
			s.slice_fail_k[k]++;
			s.slice_ns_fail_k[k] += static_cast<uint64_t>(ns.count());
		}
	}
	if (s.cur_topo) s.slices_topo++;
	{
		const double ms = static_cast<double>(ns.count()) / 1e6;
		const int    b  = ms < 0.25 ? 0 : ms < 0.5 ? 1 : ms < 1 ? 2 : ms < 2 ? 3 : ms < 4 ? 4 : 5;
		s.slice_hist[b] += ns;
		s.slice_hist_n[b]++;
	}
	s.cur_mask = 0;
	s.cur_topo = false;
	{
		std::vector<std::pair<uint64_t, uint64_t>> merged;
		merged.reserve(s.marks.size());
		for (const auto& m: s.marks) merged.emplace_back(m.begin, m.end);
		std::sort(merged.begin(), merged.end());
		size_t w = 0;
		for (size_t i = 1; i < merged.size(); i++) {
			if (merged[i].first > merged[w].second) merged[++w] = merged[i];
			else merged[w].second = std::max(merged[w].second, merged[i].second);
		}
		if (!merged.empty()) merged.resize(w + 1);
		for (int d = Detail::Back - 1; d > 0; d--) s.prev[d].swap(s.prev[d - 1]);
		s.prev[0].swap(merged);
		s.marks.clear();
		s.item_in_slice = 0;
	}
	if (const uint32_t g = t.global.load(std::memory_order_relaxed); g != s.last_global) {
		s.global_bumps_seen++;
		s.last_global = g;
	}
	t.slice.fetch_add(1, std::memory_order_relaxed);
	if (now - s.last < std::chrono::seconds(10)) return;
	const double secs = std::chrono::duration<double>(now - s.last).count();
	const auto   per  = [&](uint64_t v) { return static_cast<double>(v) / std::max(secs, 0.001); };
	const auto   pct  = [](uint64_t a, uint64_t b) { return 100.0 * static_cast<double>(a) / static_cast<double>(std::max<uint64_t>(b, 1)); };
	std::fprintf(stderr,
	             "[seg-census] %.1f s: items %.0f/s (ReadSet invalid %.2f %%, no pages %.1f %%) | newest change on "
	             "the item's pages d slices back, d=0..8 / older / never: %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f "
	             "/ %.1f / %.1f %% | items re-run at 1/2/4/8 ahead: %.2f / %.2f / %.2f / %.2f %% | invalid with a "
	             "change within 8 slices %.1f %% of invalid\n",
	             secs, per(s.items), pct(s.invalid, s.items), pct(s.no_pages, s.items), pct(s.dist[0], s.items),
	             pct(s.dist[1], s.items), pct(s.dist[2], s.items), pct(s.dist[3], s.items), pct(s.dist[4], s.items),
	             pct(s.dist[5], s.items), pct(s.dist[6], s.items), pct(s.dist[7], s.items), pct(s.dist[8], s.items),
	             pct(s.dist[9], s.items), pct(s.dist[10], s.items), pct(s.item_fail_k[0], s.items),
	             pct(s.item_fail_k[1], s.items), pct(s.item_fail_k[2], s.items), pct(s.item_fail_k[3], s.items),
	             pct(s.invalid_recent, s.invalid));
	std::fprintf(stderr,
	             "[seg-census] slices %.0f/s, %.3f ms each | slices with a re-run item at 1/2/4/8 ahead: %.1f / %.1f / "
	             "%.1f / %.1f %% (their time %.1f / %.1f / %.1f / %.1f ms/s) | slice time <0.25/<0.5/<1/<2/<4/>=4 ms: "
	             "%.0f %.0f %.0f %.0f %.0f %.0f slices/s, %.0f %.0f %.0f %.0f %.0f %.0f ms/s | global bumps in %.0f "
	             "slices/s\n",
	             per(s.slices), static_cast<double>(s.slice_ns) / 1e6 / static_cast<double>(std::max<uint64_t>(s.slices, 1)),
	             pct(s.slice_fail_k[0], s.slices), pct(s.slice_fail_k[1], s.slices), pct(s.slice_fail_k[2], s.slices),
	             pct(s.slice_fail_k[3], s.slices), per(s.slice_ns_fail_k[0]) / 1e6, per(s.slice_ns_fail_k[1]) / 1e6,
	             per(s.slice_ns_fail_k[2]) / 1e6, per(s.slice_ns_fail_k[3]) / 1e6, per(s.slice_hist_n[0]),
	             per(s.slice_hist_n[1]), per(s.slice_hist_n[2]), per(s.slice_hist_n[3]), per(s.slice_hist_n[4]),
	             per(s.slice_hist_n[5]), per(static_cast<uint64_t>(s.slice_hist[0].count())) / 1e6,
	             per(static_cast<uint64_t>(s.slice_hist[1].count())) / 1e6,
	             per(static_cast<uint64_t>(s.slice_hist[2].count())) / 1e6,
	             per(static_cast<uint64_t>(s.slice_hist[3].count())) / 1e6,
	             per(static_cast<uint64_t>(s.slice_hist[4].count())) / 1e6,
	             per(static_cast<uint64_t>(s.slice_hist[5].count())) / 1e6, per(s.global_bumps_seen));
	std::fprintf(stderr,
	             "[seg-census] obtains %.0f/s, stream shortcut %.0f/s, copy uploads %.0f/s (inside a render pass "
	             "%.0f/s) | buffers created %.1f/s, joined %.1f/s | images inserted %.1f/s, unregistered %.1f/s, "
	             "refreshed %.1f/s | slices with any of these %.1f %%\n",
	             per(s.obtains), per(s.stream), per(s.copies), per(s.copies_in_pass),
	             per(s.topo[static_cast<int>(Topo::BufferCreate)]), per(s.topo[static_cast<int>(Topo::BufferJoin)]),
	             per(s.topo[static_cast<int>(Topo::ImageInsert)]), per(s.topo[static_cast<int>(Topo::ImageUnregister)]),
	             per(s.topo[static_cast<int>(Topo::ImageRefresh)]), pct(s.slices_topo, s.slices));
	std::fprintf(stderr,
	             "[seg-census] bytes: items whose ReadSet bytes overlap a GPU-write mark of the same slice, items back "
	             "1 / 2-4 / 5-16 / 17-64 / 65-256 / 257+: %.2f %.2f %.2f %.2f %.2f %.2f %% | of an earlier slice, slices "
	             "back 1 / 2 / 3-4 / 5-8: %.3f %.3f %.3f %.3f %% | none %.1f %% (invalid among none %.2f %% of items) | "
	             "marks list full %.0f/s | image refresh calls %.0f/s (uploads counted above as refreshed)\n",
	             pct(s.byte_item[0], s.items), pct(s.byte_item[1], s.items), pct(s.byte_item[2], s.items),
	             pct(s.byte_item[3], s.items), pct(s.byte_item[4], s.items), pct(s.byte_item[5], s.items),
	             pct(s.byte_slice[0], s.items), pct(s.byte_slice[1], s.items), pct(s.byte_slice[2], s.items),
	             pct(s.byte_slice[3], s.items), pct(s.byte_none, s.items), pct(s.byte_invalid_none, s.items),
	             per(s.mark_overflow), per(s.refresh_calls));
	const auto keep_begin = s.slice_begin;
	std::vector<std::pair<uint64_t, uint64_t>> keep_prev[Detail::Back];
	for (int d = 0; d < Detail::Back; d++) keep_prev[d] = std::move(s.prev[d]);
	auto       keep_marks = std::move(s.marks);
	const auto keep_item  = s.item_in_slice;
	const auto keep_glob  = s.last_global;
	s                     = {};
	s.slice_begin         = keep_begin;
	s.last_global         = keep_glob;
	for (int d = 0; d < Detail::Back; d++) s.prev[d] = std::move(keep_prev[d]);
	s.marks         = std::move(keep_marks);
	s.item_in_slice = keep_item;
	s.last                = now;
}

} // namespace Libs::Graphics::SegCensus

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SEGCENSUS_H_ */
