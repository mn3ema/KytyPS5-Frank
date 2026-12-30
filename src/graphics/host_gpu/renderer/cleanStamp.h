#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CLEANSTAMP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CLEANSTAMP_H_

// v495 W4 (docs/worker_prep_design_20261129.md): change stamps of the buffer cache's GPU-dirty state.
// Every change of the GPU-dirty set or the downloading set (BufferCache, RangeSet change hook) bumps
// the stamps of the range after the change: one stamp per 4 KB page for small ranges, one per 2 MB
// region for larger ones, a global stamp for very large ones and Clear. Slots are hashed without tags:
// a collision only bumps more than needed.
//
// Use: the draw-prep scanner captures a page's stamps BEFORE its clean check reads the page; if the
// GPU thread later finds the same stamps, nothing changed the page's GPU-dirty or downloading state
// since, so a page (or sub-range) that was clean for the scanner is still clean, and ReadSet::Validate
// can compare the bytes without asking the buffer cache again. CPU writes are not covered: the byte
// compare still catches them.

#include <algorithm>
#include "common/cachedGetenv.h"
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::CleanStamp {

struct Stamp {
	uint32_t page   = 0;
	uint32_t region = 0;
	uint32_t global = 0;
	[[nodiscard]] bool operator==(const Stamp&) const = default;
};

namespace Detail {
inline constexpr uint32_t PageSlots   = 1u << 20u;
inline constexpr uint32_t RegionSlots = 1u << 14u;
inline constexpr uint64_t PageBits    = 12;
inline constexpr uint64_t RegionBits  = 21;
inline constexpr uint64_t MaxPages    = 64;
inline constexpr uint64_t MaxRegions  = 4096;
struct Tables {
	std::atomic<uint32_t> page[PageSlots] {};
	std::atomic<uint32_t> region[RegionSlots] {};
	std::atomic<uint32_t> global {0};
};
inline Tables& Get() {
	static Tables t;
	return t;
}
inline uint32_t PageSlot(uint64_t page) {
	return static_cast<uint32_t>((page * 0x9e3779b97f4a7c15ull) >> 44u) & (PageSlots - 1u);
}
inline uint32_t RegionSlot(uint64_t region) {
	return static_cast<uint32_t>((region * 0x9e3779b97f4a7c15ull) >> 50u) & (RegionSlots - 1u);
}
} // namespace Detail

// v504 R0b census (KYTY_SEG_CENSUS=1, segCensus.h): the PM4 slice in which each page / region / the
// global state last changed, so the GPU thread can tell how many slices back a ReadSet's pages changed.
namespace Census {
inline bool Enabled() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_SEG_CENSUS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
struct Tables {
	std::atomic<uint32_t> slice {1};
	std::atomic<uint32_t> page[Detail::PageSlots] {};
	std::atomic<uint32_t> region[Detail::RegionSlots] {};
	std::atomic<uint32_t> global {0};
};
inline Tables& Get() {
	static Tables t;
	return t;
}
// The slice of the last change touching the page at `page_address` (0: none seen).
inline uint32_t LastChange(uint64_t page_address) {
	auto& t = Get();
	return std::max({t.page[Detail::PageSlot(page_address >> Detail::PageBits)].load(std::memory_order_relaxed),
	                 t.region[Detail::RegionSlot(page_address >> Detail::RegionBits)].load(std::memory_order_relaxed),
	                 t.global.load(std::memory_order_relaxed)});
}
} // namespace Census

// After a change of GPU-dirty or downloading state over [address, address + size).
inline void Bump(uint64_t address, uint64_t size) {
	auto& t = Detail::Get();
	if (size == 0) return;
	const bool     census = Census::Enabled();
	const uint32_t slice  = census ? Census::Get().slice.load(std::memory_order_relaxed) : 0;
	if (size == UINT64_MAX || address + size < address) {
		t.global.fetch_add(1, std::memory_order_release);
		if (census) Census::Get().global.store(slice, std::memory_order_relaxed);
		return;
	}
	const uint64_t first = address >> Detail::PageBits, last = (address + size - 1) >> Detail::PageBits;
	if (last - first < Detail::MaxPages) {
		for (uint64_t p = first; p <= last; p++) {
			t.page[Detail::PageSlot(p)].fetch_add(1, std::memory_order_release);
			if (census) Census::Get().page[Detail::PageSlot(p)].store(slice, std::memory_order_relaxed);
		}
		return;
	}
	const uint64_t rfirst = address >> Detail::RegionBits, rlast = (address + size - 1) >> Detail::RegionBits;
	if (rlast - rfirst < Detail::MaxRegions) {
		for (uint64_t r = rfirst; r <= rlast; r++) {
			t.region[Detail::RegionSlot(r)].fetch_add(1, std::memory_order_release);
			if (census) Census::Get().region[Detail::RegionSlot(r)].store(slice, std::memory_order_relaxed);
		}
		return;
	}
	t.global.fetch_add(1, std::memory_order_release);
	if (census) Census::Get().global.store(slice, std::memory_order_relaxed);
}

// Global bump: a mapping change, or anything the stamps do not track range by range.
inline void BumpAll() {
	Detail::Get().global.fetch_add(1, std::memory_order_release);
	if (Census::Enabled()) Census::Get().global.store(Census::Get().slice.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

// The stamps of the 4 KB page holding `address`.
inline Stamp Capture(uint64_t address) {
	auto& t = Detail::Get();
	return {t.page[Detail::PageSlot(address >> Detail::PageBits)].load(std::memory_order_acquire),
	        t.region[Detail::RegionSlot(address >> Detail::RegionBits)].load(std::memory_order_acquire),
	        t.global.load(std::memory_order_acquire)};
}

} // namespace Libs::Graphics::CleanStamp

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CLEANSTAMP_H_ */
