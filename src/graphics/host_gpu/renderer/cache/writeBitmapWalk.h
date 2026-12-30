#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_WRITEBITMAPWALK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_WRITEBITMAPWALK_H_

// w228: the two set walks of BufferCache::ProcessBitmapCopy (once a frame on the GPU thread, 0.5 ms), with the same results:
// - neighbouring written pages are one run across bitmap words, looked up once in the sets;
// - the last era of single pages is kept per 32-page block (one lookup a word instead of one a page);
// - the pages to release come from sorted lists instead of a temporary RangeSet.

#include "graphics/host_gpu/rangeSet.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::WriteBitmapWalk {

constexpr uint64_t PageBits  = 12;
constexpr uint64_t PageBytes = uint64_t {1} << PageBits;

// Page address -> the last era that wrote it.
class PageEras {
public:
	// The pages of `bits` in the 32-page block at `block` were written in `era`; returns the bits not known before.
	uint32_t Touch(uint64_t block, uint32_t bits, uint64_t era) {
		auto&          entry = m_blocks[block];
		const uint32_t fresh = bits & ~entry.known;
		entry.known |= bits;
		m_count += static_cast<size_t>(std::popcount(fresh));
		for (uint32_t rest = bits; rest != 0; rest &= rest - 1u) {
			entry.eras[std::countr_zero(rest)] = era;
		}
		return fresh;
	}
	// One page, only if it is not known yet (try_emplace).
	bool TryAdd(uint64_t page, uint64_t era) {
		auto&          entry = m_blocks[page & ~(PageBytes * 32u - 1u)];
		const uint32_t index = static_cast<uint32_t>(page >> PageBits) & 31u;
		if (((entry.known >> index) & 1u) != 0) {
			return false;
		}
		entry.known |= 1u << index;
		entry.eras[index] = era;
		m_count++;
		return true;
	}
	[[nodiscard]] int64_t Find(uint64_t page) const {
		const auto it = m_blocks.find(page & ~(PageBytes * 32u - 1u));
		const auto i  = static_cast<uint32_t>(page >> PageBits) & 31u;
		return it != m_blocks.end() && ((it->second.known >> i) & 1u) != 0 ? static_cast<int64_t>(it->second.eras[i]) : -1;
	}
	// Forgets the pages last written before era - keep; expired(address, bytes) for each run of them.
	template <typename Func>
	void Expire(uint64_t era, uint64_t keep, Func&& expired) {
		for (auto it = m_blocks.begin(); it != m_blocks.end();) {
			auto&    entry = it->second;
			uint32_t gone  = 0;
			for (uint32_t rest = entry.known; rest != 0; rest &= rest - 1u) {
				const auto i = std::countr_zero(rest);
				if (entry.eras[i] + keep < era) gone |= 1u << i;
			}
			entry.known &= ~gone;
			m_count -= static_cast<size_t>(std::popcount(gone));
			ForEachRun(gone, [&](uint32_t first, uint32_t count) { expired(it->first + (uint64_t {first} << PageBits), uint64_t {count} << PageBits); });
			it = entry.known == 0 ? m_blocks.erase(it) : std::next(it);
		}
	}
	[[nodiscard]] size_t size() const { return m_count; }

	template <typename Func>
	static void ForEachRun(uint32_t bits, Func&& func) {
		while (bits != 0) {
			const auto     first = static_cast<uint32_t>(std::countr_zero(bits));
			const uint32_t count = static_cast<uint32_t>(std::countr_one(bits >> first));
			func(first, count);
			bits &= count == 32u ? 0u : ~(((1u << count) - 1u) << first);
		}
	}

private:
	struct Entry {
		uint32_t known = 0;
		uint64_t eras[32] {};
	};
	std::unordered_map<uint64_t, Entry> m_blocks;
	size_t                              m_count = 0;
};

// One stretch of the bitmap (its words from word_begin on): the prediction and the written set take its pages; pages no GPU-written range
// touches go to `protect`. note(address, bytes): a change of `predicted`.
template <typename Note>
void Written(const uint32_t* words, uint64_t word_begin, uint64_t word_count, uint64_t era, PageEras& seen,
             std::unordered_map<uint64_t, uint64_t>& seen_blocks, RangeSet& predicted, Note&& note, const RangeSet& modified, RangeSet& written,
             std::vector<uint64_t>& protect, uint64_t& written_pages, uint64_t& fresh_pages) {
	uint64_t   run_begin = 0, run_end = 0; // the open run (addresses)
	const auto close = [&] {
		if (run_begin == run_end) {
			return;
		}
		uint64_t at = run_begin; // pages before it are placed
		modified.ForEachInRange(run_begin, run_end - run_begin, [&](uint64_t from, uint64_t to) {
			const auto first = std::max(at, from & ~(PageBytes - 1u));
			const auto last  = (to + PageBytes - 1u) & ~(PageBytes - 1u);
			for (; at < first; at += PageBytes) {
				protect.push_back(at);
			}
			if (first < last) {
				if (!written.Contains(first, last - first)) {
					written.Add(first, last - first);
				}
				at = last;
			}
		});
		for (; at < run_end; at += PageBytes) {
			protect.push_back(at);
		}
		run_begin = run_end = 0;
	};
	for (uint64_t k = 0; k < word_count; k++) {
		const uint32_t bits = words[k];
		if (bits == 0) {
			continue;
		}
		const uint64_t block = ((word_begin + k) << 5u) << PageBits;
		written_pages += static_cast<uint64_t>(std::popcount(bits));
		if (bits == ~0u) {
			if (const auto [it, inserted] = seen_blocks.try_emplace(block, era); inserted) {
				predicted.Add(block, PageBytes * 32u);
				note(block, PageBytes * 32u);
				fresh_pages += 32u;
			} else {
				it->second = era;
			}
		} else {
			const uint32_t fresh = seen.Touch(block, bits, era);
			fresh_pages += static_cast<uint64_t>(std::popcount(fresh));
			PageEras::ForEachRun(fresh, [&](uint32_t first, uint32_t count) {
				predicted.Add(block + (uint64_t {first} << PageBits), uint64_t {count} << PageBits);
				note(block + (uint64_t {first} << PageBits), uint64_t {count} << PageBits);
			});
		}
		PageEras::ForEachRun(bits, [&](uint32_t first, uint32_t count) {
			const auto begin = block + (uint64_t {first} << PageBits);
			if (begin != run_end || run_begin == run_end) {
				close();
				run_begin = begin;
			}
			run_end = begin + (uint64_t {count} << PageBits);
		});
	}
	close();
}

// The whole pages of [begin, end) that are GPU-written and tracked but neither in the written set nor being downloaded, as runs in order.
struct ReleaseLists {
	std::vector<std::pair<uint64_t, uint64_t>> candidates, keep;
};
inline void Release(uint64_t begin, uint64_t end, const RangeSet& modified, const RangeSet& tracked, const RangeSet& written,
                    const RangeSet& downloading, ReleaseLists& lists, std::vector<std::pair<uint64_t, uint64_t>>& release) {
	auto& candidates = lists.candidates;
	auto& keep       = lists.keep;
	candidates.clear();
	keep.clear();
	modified.ForEachInRange(begin, end - begin, [&](uint64_t from, uint64_t to) {
		tracked.ForEachInRange(from, to - from, [&](uint64_t tb, uint64_t te) {
			const auto pb = (tb + PageBytes - 1u) & ~(PageBytes - 1u);
			const auto pe = te & ~(PageBytes - 1u);
			if (pb < pe) {
				if (!candidates.empty() && candidates.back().second == pb) {
					candidates.back().second = pe;
				} else {
					candidates.emplace_back(pb, pe);
				}
			}
		});
	});
	if (candidates.empty()) {
		return;
	}
	written.ForEachInRange(begin, end - begin, [&](uint64_t from, uint64_t to) { keep.emplace_back(from, to); });
	const auto own = static_cast<std::ptrdiff_t>(keep.size());
	downloading.ForEachInRange(begin, end - begin, [&](uint64_t from, uint64_t to) {
		keep.emplace_back(from & ~(PageBytes - 1u), (to + PageBytes - 1u) & ~(PageBytes - 1u));
	});
	std::inplace_merge(keep.begin(), keep.begin() + own, keep.end());
	size_t k = 0;
	for (auto [from, to]: candidates) {
		while (k < keep.size() && keep[k].second <= from) k++;
		for (size_t i = k; i < keep.size() && keep[i].first < to && from < to; i++) {
			if (keep[i].second <= from) continue;
			if (keep[i].first > from) release.emplace_back(from, keep[i].first);
			from = std::max(from, keep[i].second);
		}
		if (from < to) release.emplace_back(from, to);
	}
}

} // namespace Libs::Graphics::WriteBitmapWalk

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_WRITEBITMAPWALK_H_
