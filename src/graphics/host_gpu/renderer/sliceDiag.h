#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLICEDIAG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLICEDIAG_H_

// v488 diagnostics (KYTY_SLICE_DIAG=1; "prepare workers" plan, reviewers 11-29): would batches of
// draws/dispatches prepared ahead by workers read guest memory that an EARLIER item of the same
// batch marks GPU-written? Workers would read before the owner applies earlier items' marks, so
// each such read is an item the owner has to redo (or a cut). Per command-processor thread:
//  - items: CpuCost::Scope (every draw/dispatch kind);
//  - writes: BufferCache::MarkGpuWritten (what the emulator tracks as GPU-written);
//  - reads: the GPU-written checks behind record-time guest reads (memory.cpp: IsGpuBufferWritten,
//    FindGpuCleanBacking / TryReadGpuCleanBacking, SRT readbacks, peeks);
//  - batches: cut every KYTY_SLICE_DIAG_ITEMS items (default 128), at guest-visible signals
//    (end-of-pipe writes) and at the end of each PM4 slice.
// Reads outside an item (packet reads: indirect registers, IB fetches...) that hit the batch's
// writes are counted apart: they would force a cut. [slice-diag] every 10 s. Read-only.

#include <algorithm>
#include "common/cachedGetenv.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::SliceDiag {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_SLICE_DIAG");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

namespace Detail {

inline uint32_t BatchItems() {
	static const uint32_t items = [] {
		const char* value = KYTY_ENV("KYTY_SLICE_DIAG_ITEMS");
		const long  v     = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
		return v > 0 ? static_cast<uint32_t>(v) : 128u;
	}();
	return items;
}

// v489: KYTY_SLICE_DIAG_SIGNAL=0: end-of-pipe writes do not cut (the GPU writes the label only after
// the owner has committed and submitted everything before it).
inline bool CutAtSignal() {
	static const bool cut = [] {
		const char* value = KYTY_ENV("KYTY_SLICE_DIAG_SIGNAL");
		return value == nullptr || value[0] != '0';
	}();
	return cut;
}

inline int KindIndex(char kind) {
	switch (kind) {
		case 'A': return 0; // direct draw (index auto)
		case 'D': return 1; // draw index
		case 'O': return 2; // draw offset
		case 'R': return 3; // draw indirect
		case 'M': return 4; // multi draw indirect
		case 'X': return 5; // dispatch direct
		case 'I': return 6; // dispatch indirect
		default: return 7;
	}
}
inline constexpr const char* KindNames = "ADORMXI?";

struct Large {
	uint64_t begin, end;
	uint32_t item;
};

struct State {
	// current batch
	std::unordered_map<uint64_t, uint32_t> pages; // 4 KB page -> first writer item (in batch)
	std::vector<Large>                     large;
	uint32_t                               items        = 0; // items begun in this batch
	int                                    depth        = 0;
	char                                   kind         = 0;
	bool                                   item_hit     = false;
	bool                                   batch_hit    = false;
	uint32_t                               first_hit_at = 0;
	int                                    writer_kind[1 << 12] {}; // item index -> kind (capped)
	// window
	uint64_t w_items = 0, w_batches = 0, w_cut_size = 0, w_cut_signal = 0, w_cut_slice = 0;
	uint64_t w_hit_items = 0, w_hit_batches = 0, w_first_hit_sum = 0, w_reads = 0, w_writes = 0;
	uint64_t w_outside_reads = 0, w_outside_hits = 0, w_pages = 0, w_large = 0, w_signals = 0;
	uint64_t w_pair[8][8] {};
	uint64_t w_kind_items[8] {}, w_kind_hits[8] {};
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static thread_local State s;
	return s;
}

// Index of the earlier item that wrote any page of [vaddr, vaddr + size), or -1.
inline int64_t Writer(State& s, uint64_t vaddr, uint64_t size) {
	const uint64_t first = vaddr >> 12u, last = (vaddr + size - 1) >> 12u;
	for (uint64_t page = first; page <= last && page - first < 64u; page++) {
		if (const auto it = s.pages.find(page); it != s.pages.end()) return it->second;
	}
	for (const auto& l: s.large) {
		if (vaddr < l.end && l.begin < vaddr + size) return l.item;
	}
	return -1;
}

inline void Report(State& s) {
	const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.last).count();
	const auto   rate = [&](uint64_t v) { return static_cast<double>(v) / std::max(secs, 0.001); };
	const auto   pct  = [](uint64_t a, uint64_t b) {
        return b != 0 ? 100.0 * static_cast<double>(a) / static_cast<double>(b) : 0.0;
	};
	std::fprintf(stderr,
	             "[slice-diag] %.1f s (batch cap %u): items %.0f/s in batches %.0f/s (avg %.1f; cuts: size %.0f/s, "
	             "guest signal %.0f/s, slice end %.0f/s) | items reading a page an earlier item of the batch marked "
	             "GPU-written: %.2f%% (%.0f/s); batches with any: %.1f%%, first at item %.1f on average | checked "
	             "reads %.1f/item, GPU-written marks %.1f/item, pages marked %.0f/batch (+%.1f large ranges) | "
	             "reads outside items %.0f/s, hitting the batch's writes %.0f/s | end-of-pipe writes not cutting %.0f/s\n",
	             secs, BatchItems(), rate(s.w_items), rate(s.w_batches),
	             s.w_batches != 0 ? static_cast<double>(s.w_items) / static_cast<double>(s.w_batches) : 0.0,
	             rate(s.w_cut_size), rate(s.w_cut_signal), rate(s.w_cut_slice), pct(s.w_hit_items, s.w_items),
	             rate(s.w_hit_items), pct(s.w_hit_batches, s.w_batches),
	             s.w_hit_batches != 0 ? static_cast<double>(s.w_first_hit_sum) / static_cast<double>(s.w_hit_batches) : 0.0,
	             s.w_items != 0 ? static_cast<double>(s.w_reads) / static_cast<double>(s.w_items) : 0.0,
	             s.w_items != 0 ? static_cast<double>(s.w_writes) / static_cast<double>(s.w_items) : 0.0,
	             s.w_batches != 0 ? static_cast<double>(s.w_pages) / static_cast<double>(s.w_batches) : 0.0,
	             s.w_batches != 0 ? static_cast<double>(s.w_large) / static_cast<double>(s.w_batches) : 0.0,
	             rate(s.w_outside_reads), rate(s.w_outside_hits), rate(s.w_signals));
	char line[512];
	int  n = std::snprintf(line, sizeof(line), "[slice-diag]   by kind (items/s, %% hit):");
	for (int k = 0; k < 8 && n < static_cast<int>(sizeof(line)); k++) {
		if (s.w_kind_items[k] == 0) continue;
		n += std::snprintf(line + n, sizeof(line) - n, " %c %.0f %.2f%% |", KindNames[k], rate(s.w_kind_items[k]),
		                   pct(s.w_kind_hits[k], s.w_kind_items[k]));
	}
	std::fprintf(stderr, "%s\n", line);
	n = std::snprintf(line, sizeof(line), "[slice-diag]   reader <- earlier writer (/s):");
	for (int r = 0; r < 8; r++) {
		for (int w = 0; w < 8 && n < static_cast<int>(sizeof(line)); w++) {
			if (s.w_pair[r][w] == 0) continue;
			n += std::snprintf(line + n, sizeof(line) - n, " %c<-%c %.0f |", KindNames[r], KindNames[w],
			                   rate(s.w_pair[r][w]));
		}
	}
	std::fprintf(stderr, "%s\n", line);
	const auto last = std::chrono::steady_clock::now(); // only the window counters reset
	s.w_items = s.w_batches = s.w_cut_size = s.w_cut_signal = s.w_cut_slice = 0;
	s.w_hit_items = s.w_hit_batches = s.w_first_hit_sum = s.w_reads = s.w_writes = 0;
	s.w_outside_reads = s.w_outside_hits = s.w_pages = s.w_large = s.w_signals = 0;
	for (auto& row: s.w_pair) std::fill(std::begin(row), std::end(row), 0);
	std::fill(std::begin(s.w_kind_items), std::end(s.w_kind_items), 0);
	std::fill(std::begin(s.w_kind_hits), std::end(s.w_kind_hits), 0);
	s.last = last;
}

enum class CutReason { Size, Signal, Slice };

inline void CutBatch(State& s, CutReason reason) {
	if (s.items == 0) return;
	s.w_batches++;
	(reason == CutReason::Size ? s.w_cut_size : reason == CutReason::Signal ? s.w_cut_signal : s.w_cut_slice)++;
	if (s.batch_hit) {
		s.w_hit_batches++;
		s.w_first_hit_sum += s.first_hit_at;
	}
	s.w_pages += s.pages.size();
	s.w_large += s.large.size();
	s.pages.clear();
	s.large.clear();
	s.items     = 0;
	s.batch_hit = false;
	if (std::chrono::steady_clock::now() - s.last >= std::chrono::seconds(10)) Report(s);
}

} // namespace Detail

inline void ItemBegin(char kind) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth++ != 0) return; // nested scope: same item
	if (s.items >= Detail::BatchItems()) Detail::CutBatch(s, Detail::CutReason::Size);
	s.kind     = kind;
	s.item_hit = false;
	if (s.items < (1u << 12u)) s.writer_kind[s.items] = Detail::KindIndex(kind);
	s.items++;
}

inline void ItemEnd() {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth == 0 || --s.depth != 0) return;
	const int k = Detail::KindIndex(s.kind);
	s.w_items++;
	s.w_kind_items[k]++;
	if (s.item_hit) {
		s.w_hit_items++;
		s.w_kind_hits[k]++;
	}
	s.kind = 0;
}

// A record-time check of whether [vaddr, vaddr + size) holds GPU-written bytes.
inline void NoteRead(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0) return;
	auto& s = Detail::Get();
	if (s.items == 0) return;
	const auto writer = Detail::Writer(s, vaddr, size);
	if (s.depth == 0) {
		s.w_outside_reads++;
		if (writer >= 0) s.w_outside_hits++;
		return;
	}
	s.w_reads++;
	const uint32_t current = s.items - 1;
	if (writer < 0 || static_cast<uint32_t>(writer) >= current) return; // none, or this item's own
	if (!s.item_hit) {
		s.item_hit = true;
		const int w = writer < (1 << 12) ? s.writer_kind[writer] : 7;
		s.w_pair[Detail::KindIndex(s.kind)][w]++;
	}
	if (!s.batch_hit) {
		s.batch_hit    = true;
		s.first_hit_at = current;
	}
}

// BufferCache::MarkGpuWritten on this thread.
inline void NoteWrite(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0) return;
	auto& s = Detail::Get();
	if (s.depth == 0 || s.items == 0) return;
	s.w_writes++;
	const uint32_t current = s.items - 1;
	const uint64_t first = vaddr >> 12u, last = (vaddr + size - 1) >> 12u;
	if (last - first >= 256u) {
		s.large.push_back({vaddr, vaddr + size, current});
		return;
	}
	for (uint64_t page = first; page <= last; page++) s.pages.emplace(page, current);
}

inline void CutSignal() {
	if (!Enabled()) return;
	if (!Detail::CutAtSignal()) {
		Detail::Get().w_signals++;
		return;
	}
	Detail::CutBatch(Detail::Get(), Detail::CutReason::Signal);
}
inline void CutSlice() {
	if (!Enabled()) return;
	Detail::CutBatch(Detail::Get(), Detail::CutReason::Slice);
}

} // namespace Libs::Graphics::SliceDiag

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLICEDIAG_H_ */
