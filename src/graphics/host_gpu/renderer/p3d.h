#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_P3D_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_P3D_H_

// w05 (12-11, docs/compute_split_plan_20261211.md): KYTY_P3D=1 (needs KYTY_P3B=1 for the batching and
// KYTY_BUFFER_PEEK=1 for the lookups; off by default). The second half of a batch of one shader's
// direct dispatches is recorded on the P3b worker WITHOUT the renderer mutex, at the same time as the
// GPU thread records the first half:
// - eligible items only (no images or samplers, no write tracking, no DMA, no ray tracing, no GPU
//   fills or SRT verification, no table-read or formatted buffers, push descriptors);
// - buffers come from BufferPeek (read-only); nothing in the buffer cache, tracker or texture cache is
//   touched on the worker: every obtain is recorded as an intent;
// - uploads (flattened SRT, shader data) go to a slab of the stream buffer reserved by the GPU thread;
// - at the join the GPU thread replays the intents through the real ObtainBuffer calls, in order (the
//   syncs, GPU-write marks, texture invalidations the serial path does), checks every one bound what
//   the worker bound, and splices the worker's segment; otherwise it drops the segment and records
//   those items itself (the replayed side effects are idempotent).
// [p3d] every 10 s.

#include "common/cachedGetenv.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace Libs::Graphics::P3d {

inline bool On() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_P3D");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

// Smallest batch split (KYTY_P3D_MIN, default 16 dispatches).
inline size_t MinBatch() {
	static const size_t n = [] {
		const char* value = KYTY_ENV("KYTY_P3D_MIN");
		const auto  v     = value != nullptr ? std::strtoull(value, nullptr, 10) : 16ull;
		return static_cast<size_t>(v < 4 ? 4 : v);
	}();
	return n;
}

// The worker's share of a split batch, in percent (KYTY_P3D_SHARE, default 70, 10..90).
inline size_t SharePercent() {
	static const size_t p = [] {
		const char* value = KYTY_ENV("KYTY_P3D_SHARE");
		const auto  v     = value != nullptr ? std::strtoull(value, nullptr, 10) : 70ull;
		return static_cast<size_t>(v < 10 ? 10 : v > 90 ? 90 : v);
	}();
	return p;
}

struct Intent {
	uint64_t vaddr = 0, size = 0;
	uint32_t slot_index = 0, slot_generation = 0;
	uint64_t handle = 0, offset = 0; // what the worker bound (VkBuffer, offset in it)
	uint64_t written_vaddr = 0, written_size = 0;
	bool     written = false, texel = false, bounded = false;
	bool     bda = false; // w11: ObtainBuffer(..., needs_device_address)
};

struct Work {
	uint8_t*            slab        = nullptr;
	uint64_t            slab_base   = 0; // offset of the slab in the stream buffer
	uint64_t            slab_size   = 0;
	uint64_t            slab_used   = 0;
	uint64_t            slab_handle = 0; // VkBuffer of the stream buffer
	uint64_t            null_handle = 0; // VkBuffer of the cache's null buffer
	void*               pipeline    = nullptr; // the current item's compute pipeline (resolved by the owner)
	uint64_t            peek_epoch = 0, unregister_epoch = 0, tick = 0;
	uint64_t            items = 0;
	int64_t             t_split = 0, worker_ns = 0; // steady-clock ns
	std::vector<Intent> intents;
	bool                failed = false;
	const char*         why    = nullptr;
	void Reset() {
		slab = nullptr;
		slab_base = slab_size = slab_used = slab_handle = null_handle = 0;
		pipeline   = nullptr;
		peek_epoch = unregister_epoch = tick = items = 0;
		t_split = worker_ns = 0;
		intents.clear();
		failed = false;
		why    = nullptr;
	}
	void Fail(const char* reason) {
		if (!failed) {
			failed = true;
			why    = reason;
		}
	}
};

// The worker's Work while it records (nullptr on every other thread).
inline Work*& Current() noexcept {
	static thread_local Work* work = nullptr;
	return work;
}

struct Stats {
	std::atomic<uint64_t> batches {0}, ineligible {0}, split {0}, worker_items {0}, spliced {0}, dropped {0},
	    dropped_items {0}, mismatch {0}, epoch {0}, failed {0}, slab_none {0};
	std::atomic<uint64_t> owner_ns {0}, owner_items {0}, wait_ns {0}, replay_ns {0}, worker_ns {0}, intents {0};
	std::atomic<int64_t> last {0};
};
inline Stats& S() {
	static Stats s;
	return s;
}
inline void Report() {
	auto&      s   = S();
	const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
	                     std::chrono::steady_clock::now().time_since_epoch())
	                     .count();
	auto prev = s.last.load(std::memory_order_relaxed);
	if (prev == 0) {
		s.last.store(now, std::memory_order_relaxed);
		return;
	}
	if (now - prev < 10000 || !s.last.compare_exchange_strong(prev, now)) return;
	const double secs = static_cast<double>(now - prev) / 1000.0;
	const auto   per  = [secs](std::atomic<uint64_t>& v) { return static_cast<double>(v.exchange(0)) / secs; };
	{
		const double oi = static_cast<double>(s.owner_items.exchange(0));
		const double wi = static_cast<double>(s.worker_items.load(std::memory_order_relaxed));
		const double on = static_cast<double>(s.owner_ns.exchange(0)), wn = static_cast<double>(s.worker_ns.exchange(0));
		const double wt = static_cast<double>(s.wait_ns.exchange(0)), rp = static_cast<double>(s.replay_ns.exchange(0));
		const double in = static_cast<double>(s.intents.exchange(0));
		std::fprintf(stderr,
		             "[p3d-time] per second: GPU-thread half %.1f ms (%.2f us/item), wait at the join %.1f ms, replay %.1f ms "
		             "(%.0f intents, %.2f us each) | worker %.1f ms (%.2f us/item)\n",
		             on / 1e6 / secs, oi > 0 ? on / 1e3 / oi : 0.0, wt / 1e6 / secs, rp / 1e6 / secs, in / secs,
		             in > 0 ? rp / 1e3 / in : 0.0, wn / 1e6 / secs, wi > 0 ? wn / 1e3 / wi : 0.0);
	}
	std::fprintf(stderr,
	             "[p3d] %.1f s, per second: batches %.0f, not split (ineligible item) %.0f, no slab %.0f, split %.0f "
	             "(worker items %.0f) | spliced %.0f, dropped %.0f (%.0f items; worker failed %.0f, epoch/tick moved "
	             "%.0f, binding differs %.0f)\n",
	             secs, per(s.batches), per(s.ineligible), per(s.slab_none), per(s.split), per(s.worker_items),
	             per(s.spliced), per(s.dropped), per(s.dropped_items), per(s.failed), per(s.epoch), per(s.mismatch));
}

} // namespace Libs::Graphics::P3d

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_P3D_H_
