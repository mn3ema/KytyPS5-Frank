#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BOOKSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BOOKSTATS_H_

// v500 diagnostics (KYTY_BOOK_STATS=1; Mac 11-30 "start it": option A, the owner-side bookkeeping).
// What batching the GPU-write marks, the written-range syncs and the page-watcher (protection) updates
// could save, measured without the per-phase profiler (one clock pair per top-level call, no nesting):
// - marks (BufferCache::MarkGpuWritten): calls, bytes, real time; per batch, how many repeat a range
//   marked earlier in the batch, and how many merged intervals the batch's marks would collapse to;
// - page-watcher updates (PageManager::UpdatePageWatchersForRegion): calls, bytes, real time, merged
//   intervals per batch the same way;
// - written-range syncs (ObtainBufferWritten's sync): calls;
// - VirtualProtect (common/protectStats.h): calls, bytes, time, how many on the GPU thread.
// Batches: PM4 slice ends (SliceDiag::CutSlice) and, separately, end-of-pipe label writes
// (SliceDiag::CutSignal), the two boundaries the reviewers named. [book] every 10 s.

#include "common/protectStats.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace Libs::Graphics::BookStats {

inline bool Enabled() {
	return Common::ProtectStats::Enabled();
}

namespace Detail {
using Range = std::pair<uint64_t, uint64_t>; // [begin, end)
struct Batch {
	std::vector<Range> ranges;
	uint64_t           calls = 0, repeats = 0;
	void               Clear() {
		ranges.clear();
		calls = repeats = 0;
	}
};
// Merged intervals of a batch's ranges (adjacent or overlapping ranges merge).
inline uint64_t MergedCount(std::vector<Range>& ranges) {
	if (ranges.empty()) return 0;
	std::sort(ranges.begin(), ranges.end());
	uint64_t count = 1;
	uint64_t end   = ranges.front().second;
	for (size_t i = 1; i < ranges.size(); i++) {
		if (ranges[i].first > end) {
			count++;
			end = ranges[i].second;
		} else {
			end = std::max(end, ranges[i].second);
		}
	}
	return count;
}
struct Kind {
	uint64_t calls = 0, bytes = 0, ns = 0;
	Batch    slice, signal;
	uint64_t slice_batches = 0, slice_merged = 0, slice_repeats = 0;
	uint64_t signal_batches = 0, signal_merged = 0, signal_repeats = 0;
	void     Note(uint64_t begin, uint64_t end) {
		calls++;
		bytes += end - begin;
		for (auto* b: {&slice, &signal}) {
			b->calls++;
			// A repeat: the exact range is among the last few noted in this batch.
			for (size_t i = b->ranges.size(), n = 0; i-- > 0 && n < 8; n++) {
				if (b->ranges[i].first == begin && b->ranges[i].second == end) {
					b->repeats++;
					break;
				}
			}
			b->ranges.emplace_back(begin, end);
		}
	}
	void Cut(bool signal_cut) {
		auto& b = signal_cut ? signal : slice;
		if (b.calls != 0) {
			(signal_cut ? signal_batches : slice_batches)++;
			(signal_cut ? signal_merged : slice_merged) += MergedCount(b.ranges);
			(signal_cut ? signal_repeats : slice_repeats) += b.repeats;
		}
		b.Clear();
	}
	void Reset() {
		calls = bytes = ns = 0;
		slice_batches = slice_merged = slice_repeats = signal_batches = signal_merged = signal_repeats = 0;
	}
};
struct State {
	Kind     marks, watch;
	uint64_t written_syncs = 0;
	uint64_t protect_calls = 0, protect_bytes = 0, protect_ns = 0, protect_gpu = 0; // at the last report
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static thread_local State s;
	return s;
}
inline void Report(State& s) {
	const auto   now  = std::chrono::steady_clock::now();
	const double secs = std::chrono::duration<double>(now - s.last).count();
	const auto   pc   = Common::ProtectStats::g_calls.load(std::memory_order_relaxed);
	const auto   pb   = Common::ProtectStats::g_bytes.load(std::memory_order_relaxed);
	const auto   pn   = Common::ProtectStats::g_ns.load(std::memory_order_relaxed);
	const auto   pg   = Common::ProtectStats::g_calls_gpu_thread.load(std::memory_order_relaxed);
	const auto   per  = [&](uint64_t v) { return static_cast<double>(v) / std::max(secs, 0.001); };
	const auto   line = [&](const char* name, const Kind& k) {
        std::fprintf(stderr,
                     "[book] %s %.1f s: %.0f calls/s, %.1f MB/s, %.1f ms/s real | per PM4 slice: %.0f batches/s, "
                     "repeats %.0f/s, merged to %.0f intervals/s | per label batch: %.0f batches/s, repeats %.0f/s, "
                     "merged to %.0f intervals/s\n",
                     name, secs, per(k.calls), per(k.bytes) / 1048576.0, per(k.ns) / 1e6, per(k.slice_batches),
                     per(k.slice_repeats), per(k.slice_merged), per(k.signal_batches), per(k.signal_repeats),
                     per(k.signal_merged));
	};
	line("marks", s.marks);
	line("watchers", s.watch);
	std::fprintf(stderr,
	             "[book] written syncs %.0f/s | VirtualProtect (all threads) %.0f calls/s, %.1f MB/s, %.1f ms/s inside "
	             "the call, %.0f/s from the GPU thread\n",
	             per(s.written_syncs), per(pc - s.protect_calls), per(pb - s.protect_bytes) / 1048576.0,
	             per(pn - s.protect_ns) / 1e6, per(pg - s.protect_gpu));
	s.marks.Reset();
	s.watch.Reset();
	s.written_syncs = 0;
	s.protect_calls = pc;
	s.protect_bytes = pb;
	s.protect_ns    = pn;
	s.protect_gpu   = pg;
	s.last          = now;
}
} // namespace Detail

// Times one top-level call (MarkGpuWritten / UpdatePageWatchersForRegion); nested calls of the same
// kind are not timed twice.
class Timer {
public:
	explicit Timer(int kind): m_kind(kind) {
		if (!Enabled()) return;
		static thread_local int depth[2] = {0, 0};
		m_depth = &depth[kind];
		if ((*m_depth)++ == 0) {
			m_on    = true;
			m_begin = std::chrono::steady_clock::now();
		}
		Common::ProtectStats::t_gpu_thread = true; // only the GPU thread marks and updates watchers
	}
	~Timer() {
		if (m_depth == nullptr) return;
		(*m_depth)--;
		if (!m_on) return;
		const auto ns = static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - m_begin).count());
		(m_kind == 0 ? Detail::Get().marks : Detail::Get().watch).ns += ns;
	}

private:
	int                                   m_kind  = 0;
	int*                                  m_depth = nullptr;
	bool                                  m_on    = false;
	std::chrono::steady_clock::time_point m_begin {};
};

inline void NoteMark(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0) return;
	Detail::Get().marks.Note(vaddr, vaddr + size);
}
inline void NoteWatch(uint64_t vaddr, uint64_t size) {
	if (!Enabled() || size == 0) return;
	Detail::Get().watch.Note(vaddr, vaddr + size);
}
inline void NoteWrittenSync() {
	if (!Enabled()) return;
	Detail::Get().written_syncs++;
}
inline void CutSlice() {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	s.marks.Cut(false);
	s.watch.Cut(false);
	if (std::chrono::steady_clock::now() - s.last >= std::chrono::seconds(10)) Detail::Report(s);
}
inline void CutSignal() {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	s.marks.Cut(true);
	s.watch.Cut(true);
}

} // namespace Libs::Graphics::BookStats

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BOOKSTATS_H_ */
