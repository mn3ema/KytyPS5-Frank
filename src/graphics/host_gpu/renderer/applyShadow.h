#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYSHADOW_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYSHADOW_H_

// v480 P1 (parallel apply, docs/parallel_apply_design_20261127.md; Mac 11-29 "go ahead"):
// KYTY_APPLY_SHADOW=1, diagnostics only. Parallel apply records segments of one submission on
// several threads; a segment cannot see what an earlier segment uploaded, so CPU->GPU uploads must
// follow a rule fixed before recording: "upload at the first item of the submission that touches the
// range". This checks the serial path against that rule. Per submission (queue, seq from DrawPrep),
// the first item (draw/dispatch ordinal) that obtained each 64 KB block of a buffer is noted; at
// every upload copy, if an EARLIER item of the same submission already obtained the range, the serial
// path uploaded later than the rule would ("late": the range became CPU-dirty after it was first used
// in the submission, so a first-touch rule would miss this upload). [apply-shadow] every 10 s.

#include <algorithm>
#include "common/cachedGetenv.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::ApplyShadow {

inline bool On() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_APPLY_SHADOW");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

namespace Detail {
constexpr uint64_t Shift    = 16;
constexpr uint64_t BigBytes = 64ull << 20u;
struct Big {
	uint64_t begin, end;
	uint32_t ordinal;
};
struct Queue {
	uint64_t                               seq = ~0ull;
	std::unordered_map<uint64_t, uint32_t> first; // block -> first ordinal
	std::vector<Big>                       big;
};
struct Example {
	uint64_t vaddr;
	uint32_t gap;
};
struct State {
	std::mutex                              mutex;
	std::unordered_map<uint32_t, Queue>     queues;
	uint64_t uploads = 0, first_touch = 0, late = 0, late_big = 0, no_key = 0, late_bytes = 0, bytes = 0;
	uint64_t gap_sum = 0;
	std::unordered_map<uint64_t, uint64_t>  late_pages; // 64 KB block -> late uploads
	std::chrono::steady_clock::time_point   last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static State s;
	return s;
}
inline Queue& Q(State& s, uint32_t queue, uint64_t seq) {
	auto& q = s.queues[queue];
	if (q.seq != seq) {
		q.seq = seq;
		q.first.clear();
		q.big.clear();
	}
	return q;
}
inline void Report(State& s) {
	const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.last).count();
	const auto   pct  = [](uint64_t a, uint64_t b) { return b != 0 ? 100.0 * static_cast<double>(a) / static_cast<double>(b) : 0.0; };
	std::fprintf(stderr,
	             "[apply-shadow] %.1f s: uploads %llu (%.1f MB), outside a draw/dispatch %llu | first touch in the submission %.1f %%, "
	             "late (an earlier item of the submission already used it) %.1f %% (%.1f MB; through a >=64 MB binding %llu), "
	             "items between first use and the upload avg %.1f\n",
	             secs, (unsigned long long)s.uploads, static_cast<double>(s.bytes) / 1048576.0, (unsigned long long)s.no_key,
	             pct(s.first_touch, s.uploads - s.no_key), pct(s.late, s.uploads - s.no_key),
	             static_cast<double>(s.late_bytes) / 1048576.0, (unsigned long long)s.late_big,
	             s.late != 0 ? static_cast<double>(s.gap_sum) / static_cast<double>(s.late) : 0.0);
	std::vector<std::pair<uint64_t, uint64_t>> top(s.late_pages.begin(), s.late_pages.end());
	std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
	for (size_t i = 0; i < top.size() && i < 8; i++) {
		std::fprintf(stderr, "[apply-shadow]   late block 0x%llx: %llu\n", (unsigned long long)(top[i].first << Shift),
		             (unsigned long long)top[i].second);
	}
	s.uploads = s.first_touch = s.late = s.late_big = s.no_key = s.late_bytes = s.bytes = s.gap_sum = 0;
	s.late_pages.clear();
	s.last = std::chrono::steady_clock::now();
}
} // namespace Detail

// GPU thread, at an obtain (binding) of [vaddr, vaddr + size) by the current item.
inline void NoteObtain(bool has_key, uint32_t queue, uint64_t seq, uint32_t ordinal, uint64_t vaddr, uint64_t size) {
	if (!has_key || size == 0) return;
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	auto&           q = Detail::Q(s, queue, seq);
	if (size >= Detail::BigBytes) {
		for (const auto& b: q.big) {
			if (b.begin == vaddr && b.end == vaddr + size) return;
		}
		q.big.push_back({vaddr, vaddr + size, ordinal});
		return;
	}
	for (uint64_t b = vaddr >> Detail::Shift; b <= (vaddr + size - 1) >> Detail::Shift; b++) {
		q.first.try_emplace(b, ordinal);
	}
}

// GPU thread, at an upload copy of [vaddr, vaddr + size).
inline void NoteUpload(bool has_key, uint32_t queue, uint64_t seq, uint32_t ordinal, uint64_t vaddr, uint64_t size) {
	if (size == 0) return;
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	s.uploads++;
	s.bytes += size;
	if (!has_key) {
		s.no_key++;
	} else {
		auto&    q        = Detail::Q(s, queue, seq);
		uint32_t earliest = ordinal;
		bool     via_big  = false;
		for (uint64_t b = vaddr >> Detail::Shift; b <= (vaddr + size - 1) >> Detail::Shift; b++) {
			const auto it = q.first.find(b);
			if (it != q.first.end()) earliest = std::min(earliest, it->second);
		}
		for (const auto& b: q.big) {
			if (vaddr < b.end && vaddr + size > b.begin && b.ordinal < earliest) {
				earliest = b.ordinal;
				via_big  = true;
			}
		}
		if (earliest < ordinal) {
			s.late++;
			s.late_bytes += size;
			s.gap_sum += ordinal - earliest;
			s.late_big += via_big ? 1u : 0u;
			s.late_pages[vaddr >> Detail::Shift]++;
		} else {
			s.first_touch++;
		}
	}
	if (std::chrono::steady_clock::now() - s.last >= std::chrono::seconds(10)) Detail::Report(s);
}

} // namespace Libs::Graphics::ApplyShadow

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYSHADOW_H_ */
