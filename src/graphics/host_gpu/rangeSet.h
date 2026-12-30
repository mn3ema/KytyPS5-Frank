#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_

#include "common/assert.h"
#include "common/cachedGetenv.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <vector>

namespace Libs::Graphics {

class RangeSet final {
public:
	RangeSet() = default;
	RangeSet(const RangeSet& other): m_ranges(other.m_ranges) {
		if (other.m_filter) {
			m_filter = std::make_unique<Filter>(*other.m_filter);
		}
	}
	RangeSet& operator=(const RangeSet& other) {
		if (this != &other) {
			m_ranges = other.m_ranges;
			m_filter = other.m_filter ? std::make_unique<Filter>(*other.m_filter) : nullptr;
		}
		return *this;
	}
	RangeSet(RangeSet&&) noexcept            = default;
	RangeSet& operator=(RangeSet&&) noexcept = default;
	~RangeSet()                              = default;

	// v495 (clean stamps): called after every change of this set, with the changed range
	// (Clear: 0, UINT64_MAX). Set on the buffer cache's GPU-dirty and downloading sets only.
	using ChangeHook = void (*)(uint64_t address, uint64_t size);
	void SetChangeHook(ChangeHook hook) { m_hook = hook; }
	// v502 diagnostics: called by the range queries (Intersects, IntersectsFiltered, Contains,
	// ForEachInRange) with the queried range. Set on the GPU-dirty set only, with KYTY_MARK_JOURNAL=1.
	void SetReadHook(ChangeHook hook) { m_read_hook = hook; }

	void Add(uint64_t address, uint64_t size) {
		// v501 ("rscontain" / KYTY_RANGESET_CONTAIN=1): a range already inside one interval changes
		// nothing; skip the erase/emplace (and the change hook, nothing changed).
		if (g_contain_fast.load(std::memory_order_relaxed) && Contains(address, size)) {
			return;
		}
		AddImpl(address, size);
		if (m_hook != nullptr) m_hook(address, size);
	}
	inline static std::atomic<bool> g_contain_fast {[] {
		const char* value = KYTY_ENV("KYTY_RANGESET_CONTAIN");
		return value != nullptr && value[0] == '1';
	}()};
	void Subtract(uint64_t address, uint64_t size) {
		SubtractImpl(address, size);
		if (m_hook != nullptr) m_hook(address, size);
	}
	// w236: Add and Subtract for each [begin, end) of a list sorted by begin. Same result as one at a time; the place in the map is
	// kept from range to range instead of being searched from the root.
	template <typename List>
	void AddSorted(const List& ranges) {
		auto it = m_ranges.end();
		bool at = false; // everything before `it` starts below the next range
		for (const auto& [address, end]: ranges) {
			if (end <= address) EXIT("invalid range-set list\n");
			it = at ? Forward(it, address) : m_ranges.lower_bound(address);
			at = true;
			if (it != m_ranges.begin() && std::prev(it)->second >= address) it = std::prev(it);
			if (it == m_ranges.end() || it->first > address || it->second < end) {
				uint64_t begin = address, last = end;
				while (it != m_ranges.end() && it->first <= last) {
					begin = std::min(begin, it->first);
					last  = std::max(last, it->second);
					it    = Erase(it);
				}
				it = EmplaceBefore(it, begin, last);
				if (m_filter) m_filter->Mark(address, end);
			}
			if (m_hook != nullptr) m_hook(address, end - address);
		}
	}
	template <typename List>
	void SubtractSorted(const List& ranges) {
		auto it = m_ranges.end();
		bool at = false;
		for (const auto& [address, end]: ranges) {
			if (end <= address) EXIT("invalid range-set list\n");
			it = at ? Forward(it, address) : m_ranges.lower_bound(address);
			at = true;
			if (it != m_ranges.begin() && std::prev(it)->second > address) it = std::prev(it);
			while (it != m_ranges.end() && it->first < end) {
				const auto begin = it->first, last = it->second;
				it = Erase(it);
				if (begin < address) (void)EmplaceBefore(it, begin, address);
				if (last > end) {
					it = EmplaceBefore(it, end, last);
					break;
				}
			}
			if (m_filter && ++m_filter->subtracts >= Filter::RebuildEvery) RebuildFilter();
			if (m_hook != nullptr) m_hook(address, end - address);
		}
	}
	void Clear() {
		ClearImpl();
		if (m_hook != nullptr) m_hook(0, UINT64_MAX);
	}

private:
	ChangeHook m_hook      = nullptr;
	ChangeHook m_read_hook = nullptr;

	void AddImpl(uint64_t address, uint64_t size) {
		const auto end = End(address, size);
		auto       it  = m_ranges.lower_bound(address);
		if (it != m_ranges.begin() && std::prev(it)->second >= address) {
			it = std::prev(it);
		}
		uint64_t begin = address;
		uint64_t last  = end;
		while (it != m_ranges.end() && it->first <= last) {
			begin = std::min(begin, it->first);
			last  = std::max(last, it->second);
			it    = Erase(it);
		}
		Emplace(begin, last);
		if (m_filter) {
			m_filter->Mark(address, end);
		}
	}

	void SubtractImpl(uint64_t address, uint64_t size) {
		const auto end = End(address, size);
		auto       it  = m_ranges.lower_bound(address);
		if (it != m_ranges.begin() && std::prev(it)->second > address) {
			it = std::prev(it);
		}
		while (it != m_ranges.end() && it->first < end) {
			const auto begin = it->first;
			const auto last  = it->second;
			it               = Erase(it);
			if (begin < address) {
				Emplace(begin, address);
			}
			if (last > end) {
				Emplace(end, last);
				break;
			}
		}
		// Subtract leaves the filter's bits set (they only over-report); rebuild it now and then.
		if (m_filter && ++m_filter->subtracts >= Filter::RebuildEvery) {
			RebuildFilter();
		}
	}

	void ClearImpl() {
		m_ranges.clear();
		if (m_filter) {
			m_filter->ClearAll();
		}
	}

public:

	// A block filter for IntersectsFiltered (v322): one bit per 64 KiB block, hashed into 2^20
	// bits. Every byte in the set has its block's bit set (Add marks the added range, Subtract keeps
	// bits, a rebuild recomputes them), so a query whose blocks are all clear has no byte in the set:
	// the answer is exact, only faster. Collisions and stale bits just fall back to the map.
	void EnableFilter() {
		if (!m_filter) {
			m_filter = std::make_unique<Filter>();
			RebuildFilter();
		}
	}

	// Intersects, answering "no" from the filter when it can. Counters: fast "no", map lookups.
	[[nodiscard]] bool IntersectsFiltered(uint64_t address, uint64_t size, uint64_t* fast = nullptr,
	                                      uint64_t* slow = nullptr) const {
		if (m_read_hook != nullptr) m_read_hook(address, size);
		if (m_filter && size != 0 && size <= UINT64_MAX - address) {
			const uint64_t first = address >> Filter::BlockBits;
			const uint64_t last  = (address + size - 1) >> Filter::BlockBits;
			if (last - first < 64) {
				bool any = false;
				for (uint64_t block = first; block <= last && !any; block++) {
					any = m_filter->Test(block);
				}
				if (!any) {
					if (fast != nullptr) {
						(*fast)++;
					}
					return false;
				}
			}
		}
		if (slow != nullptr) {
			(*slow)++;
		}
		const auto end = End(address, size); // Intersects without its read hook (counted above)
		auto       it  = m_ranges.lower_bound(address);
		if (it != m_ranges.begin() && std::prev(it)->second > address) {
			return true;
		}
		return it != m_ranges.end() && it->first < end;
	}

	template <typename Func>
	void ForEach(Func&& func) const {
		for (const auto& [begin, end]: m_ranges) {
			func(begin, end);
		}
	}

	[[nodiscard]] bool Intersects(uint64_t address, uint64_t size) const {
		if (m_read_hook != nullptr) m_read_hook(address, size);
		const auto end = End(address, size);
		auto       it  = m_ranges.lower_bound(address);
		if (it != m_ranges.begin() && std::prev(it)->second > address) {
			return true;
		}
		return it != m_ranges.end() && it->first < end;
	}

	[[nodiscard]] bool Contains(uint64_t address, uint64_t size) const {
		if (m_read_hook != nullptr) m_read_hook(address, size);
		const auto end = End(address, size);
		auto       it  = m_ranges.upper_bound(address);
		if (it == m_ranges.begin()) {
			return false;
		}
		--it;
		return it->first <= address && it->second >= end;
	}

	template <typename Func>
	void ForEachInRange(uint64_t address, uint64_t size, Func&& func) const {
		if (m_read_hook != nullptr) m_read_hook(address, size);
		const auto end = End(address, size);
		auto       it  = m_ranges.upper_bound(address);
		if (it != m_ranges.begin()) {
			--it;
		}
		for (; it != m_ranges.end() && it->first < end; ++it) {
			const auto begin = std::max(address, it->first);
			const auto last  = std::min(end, it->second);
			if (begin < last) {
				func(begin, last);
			}
		}
	}

	// Like ForEachInRange, but passes each overlapping range whole instead of clipped.
	template <typename Func>
	void ForEachOverlapping(uint64_t address, uint64_t size, Func&& func) const {
		const auto end = End(address, size);
		auto       it  = m_ranges.upper_bound(address);
		if (it != m_ranges.begin()) {
			--it;
		}
		for (; it != m_ranges.end() && it->first < end; ++it) {
			if (it->second > address) {
				func(it->first, it->second);
			}
		}
	}

	[[nodiscard]] bool   Empty() const { return m_ranges.empty(); }
	// The lowest start and the highest end (the set must not be empty).
	[[nodiscard]] uint64_t Lowest() const { return m_ranges.begin()->first; }
	[[nodiscard]] uint64_t Highest() const { return m_ranges.rbegin()->second; }
	[[nodiscard]] size_t Count() const { return m_ranges.size(); }

private:
	// Two bit arrays: Mark sets bits in the active one; a rebuild fills the other and then makes it
	// active, so a reader that does not hold the writer's lock (the GPU thread's unlocked
	// HasGpuDirtyBytes, as with the map) never sees a half-cleared array. Words are relaxed atomics.
	struct Filter {
		static constexpr unsigned BlockBits    = 16;
		static constexpr uint64_t IndexBits    = 20;
		static constexpr uint64_t IndexMask    = (uint64_t {1} << IndexBits) - 1u;
		static constexpr size_t   WordCount    = (size_t {1} << IndexBits) / 64;
		static constexpr uint32_t RebuildEvery = 2048;
		std::unique_ptr<std::atomic<uint64_t>[]> bits[2] {
		    std::make_unique<std::atomic<uint64_t>[]>(WordCount),
		    std::make_unique<std::atomic<uint64_t>[]>(WordCount)};
		std::atomic<int> active {0};
		uint32_t         subtracts = 0;

		Filter() = default;
		Filter(const Filter& other) {
			const int a = other.active.load(std::memory_order_acquire);
			for (size_t i = 0; i < WordCount; i++) {
				bits[0][i].store(other.bits[a][i].load(std::memory_order_relaxed),
				                 std::memory_order_relaxed);
			}
			subtracts = other.subtracts;
		}
		Filter& operator=(const Filter&) = delete;

		[[nodiscard]] bool Test(uint64_t block) const {
			const auto index = block & IndexMask;
			const auto word  = bits[active.load(std::memory_order_acquire)][index >> 6u].load(
                std::memory_order_relaxed);
			return ((word >> (index & 63u)) & 1u) != 0;
		}
		static void MarkInto(std::atomic<uint64_t>* words, uint64_t begin, uint64_t end) {
			const uint64_t first = begin >> BlockBits;
			const uint64_t last  = (end - 1) >> BlockBits;
			if (last - first >= IndexMask) {
				for (size_t i = 0; i < WordCount; i++) {
					words[i].store(~uint64_t {0}, std::memory_order_relaxed);
				}
				return;
			}
			for (uint64_t block = first; block <= last; block++) {
				const auto index = block & IndexMask;
				words[index >> 6u].fetch_or(uint64_t {1} << (index & 63u), std::memory_order_relaxed);
			}
		}
		void Mark(uint64_t begin, uint64_t end) {
			MarkInto(bits[active.load(std::memory_order_relaxed)].get(), begin, end);
		}
		void ClearAll() {
			for (auto& array: bits) {
				for (size_t i = 0; i < WordCount; i++) {
					array[i].store(0, std::memory_order_relaxed);
				}
			}
			subtracts = 0;
		}
	};

	void RebuildFilter() {
		const int next  = 1 - m_filter->active.load(std::memory_order_relaxed);
		auto*     words = m_filter->bits[next].get();
		for (size_t i = 0; i < Filter::WordCount; i++) {
			words[i].store(0, std::memory_order_relaxed);
		}
		for (const auto& [begin, end]: m_ranges) {
			Filter::MarkInto(words, begin, end);
		}
		m_filter->active.store(next, std::memory_order_release);
		m_filter->subtracts = 0;
	}

	static uint64_t End(uint64_t address, uint64_t size) {
		if (size == 0 || size > UINT64_MAX - address) {
			EXIT("invalid range-set address or size\n");
		}
		return address + size;
	}

	// v438zl: a removed range's map node is kept (up to MaxSpare) and the next added range reuses
	// it, so a set that changes all the time (the GPU-written ranges: marked at every writing
	// dispatch, cleared at every download) stops going to the heap twice per change. In the fight
	// 48-byte nodes from the obtain and dispatch paths were ~110,000 of 1.2 million allocations a
	// second (A6, 2026-11-16). The map's content and order are those of erase and emplace: an
	// extracted node re-inserted under a new key is what emplace would have made, and emplace's
	// "the key is already there: nothing changes" is insert's too (the node is then dropped).
	// Spare nodes are not copied; a move takes them along.
	// KYTY_RANGE_NODE_REUSE=0 turns it off (for an A/B).
	using Map = std::map<uint64_t, uint64_t>;
	static constexpr size_t MaxSpare = 64;
	static bool NodeReuse() {
		static const bool enabled = [] {
			const char* value = KYTY_ENV("KYTY_RANGE_NODE_REUSE");
			return value == nullptr || value[0] != '0';
		}();
		return enabled;
	}

	Map::iterator Erase(Map::iterator it) {
		const auto next = std::next(it);
		if (NodeReuse() && m_spare.size() < MaxSpare) {
			m_spare.push_back(m_ranges.extract(it));
		} else {
			m_ranges.erase(it);
		}
		return next;
	}
	void Emplace(uint64_t begin, uint64_t last) {
		if (m_spare.empty()) {
			m_ranges.emplace(begin, last);
			return;
		}
		auto node = std::move(m_spare.back());
		m_spare.pop_back();
		node.key()    = begin;
		node.mapped() = last;
		m_ranges.insert(std::move(node));
	}

	// w236: the first range at or above `address`, from a place at or before it.
	Map::iterator Forward(Map::iterator it, uint64_t address) {
		for (int step = 0; step < 8; step++, ++it) {
			if (it == m_ranges.end() || it->first >= address) return it;
		}
		return m_ranges.lower_bound(address);
	}
	Map::iterator EmplaceBefore(Map::iterator next, uint64_t begin, uint64_t last) {
		if (m_spare.empty()) return m_ranges.emplace_hint(next, begin, last);
		auto node = std::move(m_spare.back());
		m_spare.pop_back();
		node.key()    = begin;
		node.mapped() = last;
		return m_ranges.insert(next, std::move(node));
	}

	Map                          m_ranges;
	std::vector<Map::node_type>  m_spare;
	std::unique_ptr<Filter>      m_filter;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RANGESET_H_
