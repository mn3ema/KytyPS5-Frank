#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SEGSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SEGSTATS_H_

// v459, KYTY_SEG_STATS=1 (diagnostic, handoff task A): can a submission be cut into 2 or 4
// segments by item count? Every draw/dispatch packet (CpuCost::Scope) records its touches at
// apply time: bound buffer ranges (read / written / atomic), images by ImageId (written or not,
// render targets as writes), index / vertex / indirect argument ranges as reads. At submission end,
// for each cut, an item in a later segment that touches a range written (not atomic) in an earlier
// segment is a conflict item; one that touches a range only touched atomically earlier is an
// atomic conflict item. Logged every 5 s as [seg-indep]. Bindless heaps and GPU-selected buffers
// are not followed, so conflicts are a lower bound.

#include <algorithm>
#include "common/cachedGetenv.h"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <vector>

namespace Libs::Graphics::SegStats {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_SEG_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

enum : uint8_t { Read = 1u, Written = 2u, Atomic = 4u, Image = 8u };

namespace Detail {

struct Touch {
	uint64_t base  = 0; // address, or image key for Image
	uint64_t end   = 0; // exclusive
	uint32_t item  = 0;
	uint8_t  flags = 0;
};

struct QueueState {
	bool                  in_submission = false;
	uint32_t              items         = 0;
	uint32_t              depth         = 0;
	uint32_t              item_touches  = 0;
	std::vector<Touch>    touches;
	std::vector<uint8_t>  item_draw;      // per item: draw with rendering open at its commit
	uint64_t              first_serial  = 0;
	uint64_t              last_serial   = 0;
	bool                  serial_set    = false;
};

constexpr uint32_t MaxQueues        = 64;
constexpr uint32_t MaxItemTouches   = 64;
constexpr uint32_t MinItems         = 200;

struct Cut {
	uint64_t subs = 0, independent = 0, items = 0, conflict = 0, atomic_conflict = 0, open_pass = 0;
	std::vector<float> shares; // per submission, conflict items / items
};

struct Totals {
	std::mutex                            mutex;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
	uint64_t subs_all = 0, subs_small = 0, items_small = 0, overflow = 0, flushed = 0, recovery = 0,
	         conversions = 0;
	// Submissions and their items by size: 1-7, 8-31, 32-63, 64-127, 128-199, 200-499, 500+.
	uint64_t size_subs[7] {}, size_items[7] {};
	Cut cuts[2]; // 2 and 4 segments
};

inline Totals& GetTotals() {
	static Totals totals;
	return totals;
}
inline thread_local uint32_t t_queue = 0;
inline QueueState& Queue() {
	static thread_local std::array<QueueState, MaxQueues> queues;
	return queues[t_queue % MaxQueues];
}

// Merged disjoint intervals of earlier segments' writes (or atomic-only touches).
struct IntervalSet {
	std::vector<std::pair<uint64_t, uint64_t>> v;
	void Clear() { v.clear(); }
	void Add(uint64_t b, uint64_t e) { v.emplace_back(b, e); }
	void Normalize() {
		if (v.empty()) return;
		std::sort(v.begin(), v.end());
		size_t out = 0;
		for (size_t i = 1; i < v.size(); i++) {
			if (v[i].first <= v[out].second) {
				v[out].second = std::max(v[out].second, v[i].second);
			} else {
				v[++out] = v[i];
			}
		}
		v.resize(out + 1);
	}
	[[nodiscard]] bool Overlaps(uint64_t b, uint64_t e) const {
		auto it = std::upper_bound(v.begin(), v.end(), std::make_pair(b, UINT64_MAX));
		if (it != v.begin() && std::prev(it)->second > b) return true;
		return it != v.end() && it->first < e;
	}
};

inline uint32_t Percentile(std::vector<float>& shares, double p) {
	if (shares.empty()) return 0;
	const size_t k = std::min(shares.size() - 1, static_cast<size_t>(p * static_cast<double>(shares.size())));
	std::nth_element(shares.begin(), shares.begin() + static_cast<std::ptrdiff_t>(k), shares.end());
	return static_cast<uint32_t>(shares[k] * 1000.0f + 0.5f); // per mille
}

inline void Evaluate(QueueState& q, Totals& t) {
	thread_local IntervalSet written_buf, atomic_buf, written_img, atomic_img;
	const uint32_t           n = q.items;
	for (int c = 0; c < 2; c++) {
		const uint32_t segments = c == 0 ? 2u : 4u;
		auto&          cut      = t.cuts[c];
		written_buf.Clear();
		atomic_buf.Clear();
		written_img.Clear();
		atomic_img.Clear();
		uint64_t conflict = 0, atomic_conflict = 0;
		size_t   ti       = 0;
		uint32_t open     = 0;
		for (uint32_t s = 0; s < segments; s++) {
			const uint32_t first = static_cast<uint32_t>(uint64_t {n} * s / segments);
			const uint32_t last  = static_cast<uint32_t>(uint64_t {n} * (s + 1) / segments);
			if (s > 0 && first > 0 && first < n && q.item_draw[first - 1] != 0 && q.item_draw[first] != 0) open++;
			const size_t seg_begin = ti;
			uint32_t     item      = UINT32_MAX;
			bool         hit = false, atomic_hit = false;
			auto         close_item = [&] {
				if (item != UINT32_MAX) {
					conflict += hit ? 1u : 0u;
					atomic_conflict += (!hit && atomic_hit) ? 1u : 0u;
				}
			};
			for (; ti < q.touches.size() && q.touches[ti].item < last; ti++) {
				const auto& x = q.touches[ti];
				if (x.item != item) {
					close_item();
					item       = x.item;
					hit        = false;
					atomic_hit = false;
				}
				if (s == 0) continue;
				const bool img = (x.flags & Image) != 0;
				const auto& w  = img ? written_img : written_buf;
				const auto& a  = img ? atomic_img : atomic_buf;
				if (w.Overlaps(x.base, x.end)) {
					hit = true;
				} else if (a.Overlaps(x.base, x.end)) {
					atomic_hit = true;
				}
			}
			if (s > 0) close_item();
			// This segment's writes join the earlier set.
			for (size_t k = seg_begin; k < ti; k++) {
				const auto& x   = q.touches[k];
				const bool  img = (x.flags & Image) != 0;
				if ((x.flags & Written) != 0 && (x.flags & Atomic) == 0) {
					(img ? written_img : written_buf).Add(x.base, x.end);
				} else if ((x.flags & Atomic) != 0) {
					(img ? atomic_img : atomic_buf).Add(x.base, x.end);
				}
			}
			written_buf.Normalize();
			atomic_buf.Normalize();
			written_img.Normalize();
			atomic_img.Normalize();
		}
		cut.subs++;
		cut.items += n;
		cut.conflict += conflict;
		cut.atomic_conflict += atomic_conflict;
		cut.independent += conflict == 0 ? 1u : 0u;
		cut.open_pass += open;
		cut.shares.push_back(static_cast<float>(conflict) / static_cast<float>(n));
	}
}

inline void PrintIfDue(Totals& t) {
	const auto now = std::chrono::steady_clock::now();
	if (now - t.last < std::chrono::seconds(5)) return;
	t.last = now;
	char line[1024];
	int  len = std::snprintf(line, sizeof(line),
	                         "[seg-indep] 5 s: submissions %llu (<%u items: %llu, %llu items), flushed inside %llu, "
	                         "recovery dispatches %llu, conversions %llu, touch overflow %llu",
	                         (unsigned long long)t.subs_all, MinItems, (unsigned long long)t.subs_small,
	                         (unsigned long long)t.items_small, (unsigned long long)t.flushed,
	                         (unsigned long long)t.recovery, (unsigned long long)t.conversions,
	                         (unsigned long long)t.overflow);
	for (int c = 0; c < 2; c++) {
		auto& cut = t.cuts[c];
		len += std::snprintf(line + len, sizeof(line) - static_cast<size_t>(len),
		                     "; cut %d: subs %llu items %llu, independent %llu, conflict items %llu (%.1f %%), atomic-only %llu "
		                     "(%.1f %%), share p50/p90/p99 %u/%u/%u per mille, pass open at cut %llu",
		                     c == 0 ? 2 : 4, (unsigned long long)cut.subs, (unsigned long long)cut.items,
		                     (unsigned long long)cut.independent, (unsigned long long)cut.conflict,
		                     cut.items != 0 ? 100.0 * static_cast<double>(cut.conflict) / static_cast<double>(cut.items) : 0.0,
		                     (unsigned long long)cut.atomic_conflict,
		                     cut.items != 0 ? 100.0 * static_cast<double>(cut.atomic_conflict) / static_cast<double>(cut.items) : 0.0,
		                     Percentile(cut.shares, 0.5), Percentile(cut.shares, 0.9), Percentile(cut.shares, 0.99),
		                     (unsigned long long)cut.open_pass);
		if (len >= static_cast<int>(sizeof(line))) break;
		cut = Cut {};
	}
	std::fprintf(stderr, "%s\n", line);
	std::fprintf(stderr,
	             "[seg-sizes] 5 s: submissions (items) by size 1-7 %llu (%llu), 8-31 %llu (%llu), 32-63 %llu (%llu), "
	             "64-127 %llu (%llu), 128-199 %llu (%llu), 200-499 %llu (%llu), 500+ %llu (%llu)\n",
	             (unsigned long long)t.size_subs[0], (unsigned long long)t.size_items[0],
	             (unsigned long long)t.size_subs[1], (unsigned long long)t.size_items[1],
	             (unsigned long long)t.size_subs[2], (unsigned long long)t.size_items[2],
	             (unsigned long long)t.size_subs[3], (unsigned long long)t.size_items[3],
	             (unsigned long long)t.size_subs[4], (unsigned long long)t.size_items[4],
	             (unsigned long long)t.size_subs[5], (unsigned long long)t.size_items[5],
	             (unsigned long long)t.size_subs[6], (unsigned long long)t.size_items[6]);
	for (int i = 0; i < 7; i++) t.size_subs[i] = t.size_items[i] = 0;
	t.subs_all = t.subs_small = t.items_small = t.overflow = t.flushed = t.recovery = t.conversions = 0;
}

} // namespace Detail

// GuestGpu::Process: the queue whose submission this thread works on now.
inline void SetQueue(uint32_t queue) {
	if (Enabled()) Detail::t_queue = queue;
}
inline void SubmissionBegin() {
	if (!Enabled()) return;
	auto& q         = Detail::Queue();
	q.in_submission = true;
	q.items         = 0;
	q.depth         = 0;
	q.touches.clear();
	q.item_draw.clear();
	q.serial_set = false;
}
inline void SubmissionEnd() {
	if (!Enabled()) return;
	auto& q = Detail::Queue();
	if (!q.in_submission) return;
	q.in_submission = false;
	auto&           t = Detail::GetTotals();
	std::lock_guard lock(t.mutex);
	t.subs_all++;
	{
		const uint32_t n = q.items;
		const int      b = n < 8 ? 0 : n < 32 ? 1 : n < 64 ? 2 : n < 128 ? 3 : n < 200 ? 4 : n < 500 ? 5 : 6;
		t.size_subs[b]++;
		t.size_items[b] += n;
	}
	if (q.serial_set && q.first_serial != q.last_serial) t.flushed++;
	if (q.items < Detail::MinItems) {
		t.subs_small++;
		t.items_small += q.items;
	} else {
		Detail::Evaluate(q, t);
	}
	Detail::PrintIfDue(t);
}
inline void ItemBegin() {
	if (!Enabled()) return;
	auto& q = Detail::Queue();
	if (!q.in_submission) return;
	if (q.depth++ == 0) {
		q.items++;
		q.item_touches = 0;
		q.item_draw.push_back(0);
	}
}
inline void ItemEnd() {
	if (!Enabled()) return;
	auto& q = Detail::Queue();
	if (q.depth != 0) q.depth--;
}
inline void Touch(uint64_t base, uint64_t size, uint8_t flags) {
	if (!Enabled() || size == 0) return;
	auto& q = Detail::Queue();
	if (!q.in_submission || q.depth == 0) return;
	if (q.item_touches >= Detail::MaxItemTouches) {
		auto&           t = Detail::GetTotals();
		std::lock_guard lock(t.mutex);
		t.overflow++;
		return;
	}
	q.item_touches++;
	q.touches.push_back({base, base + size, q.items - 1u, flags});
}
inline void TouchImage(uint32_t index, uint32_t generation, bool written) {
	const uint64_t key = (uint64_t {generation} << 32u) | index;
	Touch(key, 1, static_cast<uint8_t>(Image | (written ? Written : Read)));
}
// CommitBindings: the command buffer serial, and for draws whether a render pass is open.
inline void NoteCommit(uint64_t serial, bool draw_rendering) {
	if (!Enabled()) return;
	auto& q = Detail::Queue();
	if (!q.in_submission || q.depth == 0) return;
	if (!q.serial_set) {
		q.first_serial = serial;
		q.serial_set   = true;
	}
	q.last_serial = serial;
	if (draw_rendering && !q.item_draw.empty()) q.item_draw.back() = 1;
}
inline void NoteRecovery() {
	if (!Enabled()) return;
	auto&           t = Detail::GetTotals();
	std::lock_guard lock(t.mutex);
	t.recovery++;
}
inline void NoteConversion() {
	if (!Enabled()) return;
	auto&           t = Detail::GetTotals();
	std::lock_guard lock(t.mutex);
	t.conversions++;
}

} // namespace Libs::Graphics::SegStats

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SEGSTATS_H_
