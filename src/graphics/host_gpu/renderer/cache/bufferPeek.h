#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BUFFERPEEK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BUFFERPEEK_H_

// R1 (docs/parallel_apply_design_20261127.md, KYTY_BUFFER_PEEK=1; off by default): a buffer lookup that
// other threads can call while the GPU thread registers and unregisters buffers.
// - One immutable Record per registered buffer (address, size, handle, device address, slot id), never
//   changed after publication. Unregistered records are retired, not freed, until shutdown (buffers are
//   created ~0-1/s in the fight; a load creates at most thousands).
// - A two-level page table with atomic bucket pointers and atomic entries (16 KB pages, as the buffer
//   cache's own table): page -> Record*.
// - An epoch bumped at every change, so a segment can stamp it at start and the committer can accept all
//   the segment's buffer peeks with one compare.
// Writers: the GPU thread only (BufferCache::ChangeRegister). Readers: any thread.
// KYTY_BUFFER_PEEK_CHECK=1 additionally compares the peek with BufferCache::PeekBuffer on the GPU thread
// and peeks from the draw-prep scanner thread ([buffer-peek] every 10 s).

#include <algorithm>
#include "common/cachedGetenv.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

namespace Libs::Graphics::BufferPeek {

inline bool Enabled() {
	static const bool on = [] {
		const char* v = KYTY_ENV("KYTY_BUFFER_PEEK");
		const char* c = KYTY_ENV("KYTY_BUFFER_PEEK_CHECK");
		return (v != nullptr && v[0] == '1') || (c != nullptr && c[0] == '1');
	}();
	return on;
}
inline bool CheckEnabled() {
	static const bool on = [] {
		const char* c = KYTY_ENV("KYTY_BUFFER_PEEK_CHECK");
		return c != nullptr && c[0] == '1';
	}();
	return on;
}

struct Record {
	uint64_t cpu_address    = 0;
	uint64_t size           = 0;
	uint64_t handle         = 0; // VkBuffer
	uint64_t device_address = 0;
	uint32_t slot_index     = 0;
	uint32_t slot_generation = 0;
	[[nodiscard]] bool InBounds(uint64_t address, uint64_t bytes) const {
		return address >= cpu_address && address + bytes <= cpu_address + size && address + bytes >= address;
	}
};

namespace Detail {
inline constexpr uint64_t PageBits   = 14; // BufferCache::CACHING_PAGEBITS (16 KB), static_assert in bufferCache.cpp
inline constexpr uint64_t SpaceBits  = 44;
inline constexpr uint64_t FirstBits  = 14;
inline constexpr uint64_t SecondBits = SpaceBits - PageBits - FirstBits;
inline constexpr uint64_t Pages      = uint64_t {1} << (SpaceBits - PageBits);
inline constexpr uint64_t BucketEntries = uint64_t {1} << SecondBits;
using Entry                             = std::atomic<const Record*>;
struct Table {
	std::atomic<Entry*>                  first[uint64_t {1} << FirstBits] {};
	std::atomic<uint64_t>                epoch {1};
	std::mutex                           retired_mutex;
	std::vector<std::unique_ptr<Record>> retired; // GPU thread only in practice; mutex for safety
	~Table() {
		for (auto& b: first) delete[] b.load(std::memory_order_relaxed);
	}
};
inline Table& T() {
	static Table t;
	return t;
}
inline std::atomic<const Record*>* Slot(uint64_t page, bool create) {
	if (page >= Pages) return nullptr;
	auto&   t      = T();
	auto&  first  = t.first[page >> SecondBits];
	Entry* bucket = first.load(std::memory_order_acquire);
	if (bucket == nullptr) {
		if (!create) return nullptr;
		bucket = new Entry[BucketEntries] {};
		first.store(bucket, std::memory_order_release); // single writer
	}
	return &bucket[page & (BucketEntries - 1)];
}
} // namespace Detail

inline uint64_t Epoch() {
	return Detail::T().epoch.load(std::memory_order_acquire);
}

// GPU thread: a buffer was registered.
inline void Publish(const Record& r) {
	if (!Enabled() || r.size == 0) return;
	auto* rec = new Record(r);
	{
		std::lock_guard lock(Detail::T().retired_mutex);
		Detail::T().retired.emplace_back(rec); // owned here; freed at shutdown
	}
	const uint64_t first = r.cpu_address >> Detail::PageBits, last = (r.cpu_address + r.size - 1) >> Detail::PageBits;
	for (uint64_t p = first; p <= last; p++) {
		if (auto* s = Detail::Slot(p, true); s != nullptr) s->store(rec, std::memory_order_release);
	}
	Detail::T().epoch.fetch_add(1, std::memory_order_acq_rel);
}

// GPU thread: a buffer is being unregistered.
inline void Retire(uint64_t cpu_address, uint64_t size, uint32_t slot_index) {
	if (!Enabled() || size == 0) return;
	const uint64_t first = cpu_address >> Detail::PageBits, last = (cpu_address + size - 1) >> Detail::PageBits;
	for (uint64_t p = first; p <= last; p++) {
		auto* s = Detail::Slot(p, false);
		if (s == nullptr) continue;
		const Record* cur = s->load(std::memory_order_relaxed);
		if (cur != nullptr && cur->slot_index == slot_index) s->store(nullptr, std::memory_order_release);
	}
	// After the entries change: a reader stamps the epoch before it peeks, so a stale peek always sees
	// a newer epoch at commit.
	Detail::T().epoch.fetch_add(1, std::memory_order_acq_rel);
}

// Any thread: the registered buffer holding [vaddr, vaddr + size), as BufferCache::PeekBuffer would find
// it (the owner of vaddr's page, if in bounds), or nullptr.
inline const Record* Peek(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0 || size == 0) return nullptr;
	auto* s = Detail::Slot(vaddr >> Detail::PageBits, false);
	if (s == nullptr) return nullptr;
	const Record* r = s->load(std::memory_order_acquire);
	return r != nullptr && r->InBounds(vaddr, size) ? r : nullptr;
}

// KYTY_BUFFER_PEEK_CHECK
namespace Check {
struct Stats {
	std::atomic<uint64_t> gpu_checks {0}, gpu_disagree {0}, other_peeks {0}, other_hits {0};
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline Stats& S() {
	static Stats s;
	return s;
}
// GPU thread: compare with the buffer cache's own answer (slot index/generation, 0/0 = none).
inline void Compare(uint64_t vaddr, uint64_t size, bool cache_has, uint32_t index, uint32_t generation,
                    uint64_t cache_base = 0, uint64_t cache_size = 0) {
	if (!CheckEnabled()) return;
	auto&         s = S();
	const Record* r = Peek(vaddr, size);
	s.gpu_checks.fetch_add(1, std::memory_order_relaxed);
	const bool agree = cache_has ? (r != nullptr && r->slot_index == index && r->slot_generation == generation)
	                             : r == nullptr;
	if (!agree && s.gpu_disagree.fetch_add(1, std::memory_order_relaxed) < 8) {
		auto*         slot = Detail::Slot(vaddr >> Detail::PageBits, false);
		const Record* raw  = slot != nullptr ? slot->load(std::memory_order_acquire) : nullptr;
		std::fprintf(stderr,
		             "[buffer-peek] disagree 0x%llx+0x%llx: cache %s %u/%u (0x%llx+0x%llx), peek %s | page slot %s, "
		             "record %u/%u 0x%llx+0x%llx | published %llu\n",
		             static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(size),
		             cache_has ? "has" : "none", index, generation, static_cast<unsigned long long>(cache_base),
		             static_cast<unsigned long long>(cache_size), r != nullptr ? "has" : "none",
		             slot == nullptr ? "missing" : raw == nullptr ? "empty" : "set", raw != nullptr ? raw->slot_index : 0u,
		             raw != nullptr ? raw->slot_generation : 0u,
		             static_cast<unsigned long long>(raw != nullptr ? raw->cpu_address : 0),
		             static_cast<unsigned long long>(raw != nullptr ? raw->size : 0),
		             static_cast<unsigned long long>(Detail::T().retired.size()));
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last < std::chrono::seconds(10)) return;
	const double   secs   = std::chrono::duration<double>(now - s.last).count();
	const uint64_t checks = s.gpu_checks.exchange(0);
	const uint64_t peeks  = s.other_peeks.exchange(0);
	const uint64_t hits   = s.other_hits.exchange(0);
	std::fprintf(stderr,
	             "[buffer-peek] %.1f s: GPU-thread checks %.0f/s, disagreements %llu | other-thread peeks %.0f/s, "
	             "found %.1f %% | epoch %llu\n",
	             secs, static_cast<double>(checks) / secs, static_cast<unsigned long long>(s.gpu_disagree.load()),
	             static_cast<double>(peeks) / secs,
	             100.0 * static_cast<double>(hits) / static_cast<double>(std::max<uint64_t>(peeks, 1)),
	             static_cast<unsigned long long>(Epoch()));
	s.last = now;
}
// Another thread (the draw-prep scanner): exercise the read path concurrently.
inline void OtherThreadPeek(uint64_t vaddr, uint64_t size) {
	if (!CheckEnabled()) return;
	auto& s = S();
	s.other_peeks.fetch_add(1, std::memory_order_relaxed);
	if (Peek(vaddr, size) != nullptr) s.other_hits.fetch_add(1, std::memory_order_relaxed);
}
} // namespace Check

} // namespace Libs::Graphics::BufferPeek

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BUFFERPEEK_H_ */
