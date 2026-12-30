#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGEPEEK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGEPEEK_H_

// R1 (docs/parallel_apply_design_20261127.md, KYTY_IMAGE_PEEK=1 / KYTY_IMAGE_PEEK_CHECK=1; off by
// default): the texture cache's image lookup without its lock, for worker threads.
// - One immutable Record per registered image (its ImageInfo and the flags PeekImageLocked reads),
//   republished whenever the GPU thread changes one of them (metadata, stencil, alias owner); old
//   records are freed 8 guest flips later (v519).
// - Slot table: slot index -> atomic Record* (chunked, stable addresses).
// - Page table (1 MB pages, as ImagePageTable): page -> atomic pointer to an immutable list of slot
//   indices, copied on every change (copy-on-write); old lists kept until shutdown.
// - Epoch bumped after every change.
// Writers: the GPU thread (under the texture cache lock). Readers: any thread.

#include "common/frameSkips.h"
#include "common/cachedGetenv.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <memory>
#include <mutex>
#include <vector>

namespace Libs::Graphics::ImagePeek {

inline bool Enabled() {
	static const bool on = [] {
		const char* v = KYTY_ENV("KYTY_IMAGE_PEEK");
		const char* c = KYTY_ENV("KYTY_IMAGE_PEEK_CHECK");
		return (v != nullptr && v[0] == '1') || (c != nullptr && c[0] == '1');
	}();
	return on;
}
inline bool CheckEnabled() {
	static const bool on = [] {
		const char* c = KYTY_ENV("KYTY_IMAGE_PEEK_CHECK");
		return c != nullptr && c[0] == '1';
	}();
	return on;
}

struct Record {
	ImageInfo info;
	uint32_t  slot_index      = 0;
	uint32_t  slot_generation = 0;
	bool      depth           = false; // depth_id set: a stencil association
	bool      alias_owner     = false;
	uint64_t  serial          = 0; // v519: unique per publication (a token compares serials, not pointers)
};

namespace Detail {
inline constexpr uint64_t PageBits   = 20; // ImagePageTable
inline constexpr uint64_t SpaceBits  = 44;
inline constexpr uint64_t FirstBits  = 12;
inline constexpr uint64_t SecondBits = SpaceBits - PageBits - FirstBits;
inline constexpr uint64_t Pages      = uint64_t {1} << (SpaceBits - PageBits);
inline constexpr uint32_t SlotChunk  = 4096;
inline constexpr uint32_t SlotChunks = 1024; // 4M slots
struct List {
	uint64_t              serial = 0;
	std::vector<uint32_t> ids;
};
using ListEntry                      = std::atomic<const List*>;
using RecEntry                       = std::atomic<const Record*>;
struct Tables {
	std::atomic<ListEntry*>              pages[uint64_t {1} << FirstBits] {};
	std::atomic<RecEntry*>               slots[SlotChunks] {};
	std::atomic<uint64_t>                epoch {1};
	std::atomic<uint64_t>                epoch_serial {1};
	// v519 (Argon 11-30: records were never freed, ~3k/s): replaced records and lists are freed
	// RetireFlips guest flips later, when no reader can still be walking them. Plans keep serials,
	// never these pointers.
	std::mutex                                     retire_mutex;
	std::vector<std::pair<uint64_t, const Record*>> retired_records;
	std::vector<std::pair<uint64_t, const List*>>   retired_lists;
	~Tables() {
		for (auto& p: pages) {
			ListEntry* b = p.load(std::memory_order_relaxed);
			if (b == nullptr) continue;
			for (uint64_t i = 0; i < (uint64_t {1} << SecondBits); i++) delete b[i].load(std::memory_order_relaxed);
			delete[] b;
		}
		for (auto& s: slots) {
			RecEntry* b = s.load(std::memory_order_relaxed);
			if (b == nullptr) continue;
			for (uint32_t i = 0; i < SlotChunk; i++) delete b[i].load(std::memory_order_relaxed);
			delete[] b;
		}
		for (auto& [f, r]: retired_records) delete r;
		for (auto& [f, l]: retired_lists) delete l;
	}
};
inline Tables& T() {
	static Tables t;
	return t;
}
inline ListEntry* PageEntry(uint64_t page, bool create) {
	if (page >= Pages) return nullptr;
	auto&      first  = T().pages[page >> SecondBits];
	ListEntry* bucket = first.load(std::memory_order_acquire);
	if (bucket == nullptr) {
		if (!create) return nullptr;
		bucket = new ListEntry[uint64_t {1} << SecondBits] {};
		first.store(bucket, std::memory_order_release);
	}
	return &bucket[page & ((uint64_t {1} << SecondBits) - 1)];
}
inline RecEntry* SlotEntry(uint32_t index, bool create) {
	const uint32_t chunk = index / SlotChunk;
	if (chunk >= SlotChunks) return nullptr;
	auto&     first  = T().slots[chunk];
	RecEntry* bucket = first.load(std::memory_order_acquire);
	if (bucket == nullptr) {
		if (!create) return nullptr;
		bucket = new RecEntry[SlotChunk] {};
		first.store(bucket, std::memory_order_release);
	}
	return &bucket[index % SlotChunk];
}
inline constexpr uint64_t RetireFlips = 8;
inline uint64_t           Flip() {
	return Common::FrameSkips::g_guest_flips.load(std::memory_order_relaxed);
}
inline uint64_t NextSerial() {
	return T().epoch_serial.fetch_add(1, std::memory_order_relaxed);
}
// GPU thread: free what was retired at least RetireFlips flips ago.
inline void Reclaim() {
	auto&          t   = T();
	const uint64_t now = Flip();
	std::lock_guard lock(t.retire_mutex);
	const auto sweep = [&](auto& v) {
		size_t w = 0;
		for (size_t i = 0; i < v.size(); i++) {
			if (v[i].first + RetireFlips <= now) {
				delete v[i].second;
			} else {
				v[w++] = v[i];
			}
		}
		v.resize(w);
	};
	if (!t.retired_records.empty() && t.retired_records.front().first + RetireFlips <= now) sweep(t.retired_records);
	if (!t.retired_lists.empty() && t.retired_lists.front().first + RetireFlips <= now) sweep(t.retired_lists);
}
inline void RetireRecord(const Record* r) {
	if (r == nullptr) return;
	std::lock_guard lock(T().retire_mutex);
	T().retired_records.emplace_back(Flip(), r);
}
inline void RetireList(const List* l) {
	if (l == nullptr) return;
	std::lock_guard lock(T().retire_mutex);
	T().retired_lists.emplace_back(Flip(), l);
}
template <class F>
inline void ForEachPage(uint64_t address, uint64_t size, F&& fn) {
	if (size == 0) return;
	for (uint64_t p = address >> PageBits, last = (address + size - 1) >> PageBits; p <= last; p++) fn(p);
}
inline void ChangeList(uint64_t page, uint32_t index, bool add) {
	auto* e = PageEntry(page, true);
	if (e == nullptr) return;
	const List* old  = e->load(std::memory_order_relaxed);
	auto*       next = new List {NextSerial(), old != nullptr ? old->ids : std::vector<uint32_t> {}};
	if (add) {
		next->ids.push_back(index);
	} else {
		for (size_t i = 0; i < next->ids.size(); i++) {
			if (next->ids[i] == index) {
				next->ids.erase(next->ids.begin() + static_cast<std::ptrdiff_t>(i));
				break;
			}
		}
	}
	e->store(next, std::memory_order_release);
	RetireList(old);
}
} // namespace Detail

inline uint64_t Epoch() {
	return Detail::T().epoch.load(std::memory_order_acquire);
}

// GPU thread: an image was registered (adds it to its pages) or one of its peeked fields changed.
inline void Publish(const Record& r, bool registering) {
	if (!Enabled()) return;
	static_assert(std::is_trivially_copyable_v<ImageInfo>);
	auto* slot = Detail::SlotEntry(r.slot_index, true);
	if (slot == nullptr) return;
	if (!registering) {
		// Republished on every render-target bind and GPU write: skip when nothing it holds changed,
		// so the epoch moves only on real changes.
		const Record* cur = slot->load(std::memory_order_relaxed);
		if (cur != nullptr && cur->slot_generation == r.slot_generation && cur->depth == r.depth &&
		    cur->alias_owner == r.alias_owner && std::memcmp(&cur->info, &r.info, sizeof(ImageInfo)) == 0) {
			return;
		}
	}
	auto* rec   = new Record(r);
	rec->serial = Detail::NextSerial();
	Detail::RetireRecord(slot->exchange(rec, std::memory_order_acq_rel));
	if (registering) {
		Detail::ForEachPage(r.info.data.address, r.info.data.size,
		                    [&](uint64_t p) { Detail::ChangeList(p, r.slot_index, true); });
	}
	Detail::T().epoch.fetch_add(1, std::memory_order_acq_rel);
	Detail::Reclaim();
}

// GPU thread: an image is being unregistered.
inline void Retire(uint64_t address, uint64_t size, uint32_t slot_index) {
	if (!Enabled()) return;
	Detail::ForEachPage(address, size, [&](uint64_t p) { Detail::ChangeList(p, slot_index, false); });
	if (auto* slot = Detail::SlotEntry(slot_index, false); slot != nullptr) {
		Detail::RetireRecord(slot->exchange(nullptr, std::memory_order_acq_rel));
	}
	Detail::T().epoch.fetch_add(1, std::memory_order_acq_rel);
	Detail::Reclaim();
}

// v517/v519: what a lock-free lookup depended on: the page lists it searched (captured before it
// searched) and every overlapping candidate record it read, by serial (records and lists are immutable;
// a serial is never reused, so equal serials mean unchanged).
struct Token {
	static constexpr int MaxPages = 4, MaxRecords = 8;
	uint64_t first_page = 0;
	int      pages      = 0;
	uint64_t lists[MaxPages] {}; // list serials (0: no list)
	int      records = 0;
	uint32_t rec_slot[MaxRecords] {};
	uint64_t rec_serial[MaxRecords] {};
	bool     ok = false; // false: too many pages or candidates to certify
};
inline void CaptureLists(uint64_t address, uint64_t size, Token& t) {
	t = {};
	if (size == 0) return;
	const uint64_t first = address >> Detail::PageBits, last = (address + size - 1) >> Detail::PageBits;
	if (last - first + 1 > static_cast<uint64_t>(Token::MaxPages)) return;
	t.first_page = first;
	t.pages      = static_cast<int>(last - first + 1);
	for (int i = 0; i < t.pages; i++) {
		auto*             e = Detail::PageEntry(first + static_cast<uint64_t>(i), false);
		const Detail::List* l = e != nullptr ? e->load(std::memory_order_acquire) : nullptr;
		t.lists[i]            = l != nullptr ? l->serial : 0;
	}
	t.ok = true;
}
inline void NoteRecord(Token& t, const Record* r) {
	if (t.records < Token::MaxRecords) {
		t.rec_slot[t.records]     = r->slot_index;
		t.rec_serial[t.records++] = r->serial;
	} else {
		t.ok = false;
	}
}
// The owner (texture cache lock held): nothing the lookup depended on changed since.
// v518: why tokens fail (0 not certifiable, 1 a page list changed, 2 a candidate record changed).
inline std::atomic<uint64_t> g_invalid[3] {};
inline bool Valid(const Token& t) {
	if (!t.ok) {
		g_invalid[0].fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	for (int i = 0; i < t.pages; i++) {
		auto*               e   = Detail::PageEntry(t.first_page + static_cast<uint64_t>(i), false);
		const Detail::List* now = e != nullptr ? e->load(std::memory_order_acquire) : nullptr;
		if ((now != nullptr ? now->serial : 0) != t.lists[i]) {
			g_invalid[1].fetch_add(1, std::memory_order_relaxed);
			return false;
		}
	}
	for (int i = 0; i < t.records; i++) {
		auto*         slot = Detail::SlotEntry(t.rec_slot[i], false);
		const Record* now  = slot != nullptr ? slot->load(std::memory_order_acquire) : nullptr;
		if (now == nullptr || now->serial != t.rec_serial[i]) {
			g_invalid[2].fetch_add(1, std::memory_order_relaxed);
			return false;
		}
	}
	return true;
}

// Any thread: the records of images registered over [address, address + size), each once, in page
// order and list order (as FindImagesInRegion, page_overlap = false, with `overlaps` its test).
template <class Overlaps, class F>
inline void ForEachInRegion(uint64_t address, uint64_t size, Overlaps&& overlaps, F&& fn) {
	std::vector<uint32_t> seen;
	Detail::ForEachPage(address, size, [&](uint64_t page) {
		auto* e = Detail::PageEntry(page, false);
		if (e == nullptr) return;
		const Detail::List* list = e->load(std::memory_order_acquire);
		if (list == nullptr) return;
		for (const uint32_t index: list->ids) {
			bool dup = false;
			for (const auto s: seen) dup = dup || s == index;
			if (dup) continue;
			seen.push_back(index);
			auto* slot = Detail::SlotEntry(index, false);
			const Record* r = slot != nullptr ? slot->load(std::memory_order_acquire) : nullptr;
			if (r != nullptr && overlaps(*r)) fn(*r);
		}
	});
}

} // namespace Libs::Graphics::ImagePeek

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_IMAGEPEEK_H_ */
