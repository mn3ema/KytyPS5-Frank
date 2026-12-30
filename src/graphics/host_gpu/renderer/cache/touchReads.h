#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_TOUCHREADS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_TOUCHREADS_H_

// w237, KYTY_TOUCH_READERS=<threads> (default 3, 0 off): the guest-memory copies of a touched-buffer walk (BufferCache::
// SynchronizeTouchedMappedBuffers: about 170 copies and 5 MB a walk in a big fight) run on helper threads while the GPU thread goes on
// with the walk; the walk's end, and any submission inside it, waits for them and helps. So the GPU thread processes no further guest
// command before every byte is read, which is what KYTY_UPLOAD_WORKER lacked (device lost, docs/build_b_prep). A helper flushes its
// write-combining buffers (SFENCE) before it says that a copy is done: the staging memory is write-combined.
// KYTY_TOUCH_READERS_CHECK=1: after each wait one copy in 16 is compared with guest memory; 2: the same with one copy in 64 left out.

#include "common/cachedGetenv.h"
#include "common/cpuAffinity.h"
#include "common/profiler.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <immintrin.h>
#include <thread>

namespace Libs::Graphics {

class TouchReads {
public:
	using Read  = void (*)(uint8_t* destination, uint64_t address, uint64_t size);
	using Check = bool (*)(const uint8_t* destination, uint64_t address, uint64_t size, void* user); // false: wrong
	struct Job {
		uint8_t* destination = nullptr;
		uint64_t address     = 0;
		uint64_t size        = 0;
	};

	explicit TouchReads(Read read, uint32_t threads): m_read(read) {
		for (uint32_t i = 0; i < threads; i++) {
			std::thread([this] { Run(); }).detach();
		}
	}

	static uint32_t Threads() {
		static const uint32_t threads = [] {
			const char* value = KYTY_ENV("KYTY_TOUCH_READERS");
			const int   n     = value != nullptr ? std::atoi(value) : 3;
			return n < 0 ? 0u : n > 8 ? 8u : static_cast<uint32_t>(n);
		}();
		return threads;
	}
	static int CheckMode() {
		static const int mode = [] {
			const char* value = KYTY_ENV("KYTY_TOUCH_READERS_CHECK");
			return value != nullptr ? std::atoi(value) : 0;
		}();
		return mode;
	}

	// The owner (GPU thread) only, from here on. False: the caller reads itself.
	bool Push(uint8_t* destination, uint64_t address, uint64_t size) {
		if (m_pushed - m_base >= Capacity) return false;
		m_jobs[m_pushed % Capacity] = {destination, address, size};
		m_pushed++;
		m_published.store(m_pushed, std::memory_order_seq_cst);
		// The first few of a walk are not worth waking anyone.
		if (!m_awake && m_pushed - m_base >= WakeAt) {
			m_awake = true;
			m_open.store(true, std::memory_order_seq_cst);
			m_open.notify_all();
		}
		return true;
	}
	// Every copy pushed is done when this returns.
	void Wait() {
		if (m_pushed == m_base) return;
		while (Take()) {}
		while (m_done.load(std::memory_order_acquire) != m_pushed) _mm_pause();
		m_base = m_pushed;
	}
	void Wait(Check check, void* user) {
		const auto from = m_base;
		Wait();
		if (CheckMode() == 0) return;
		for (auto i = from; i != m_pushed; i++) {
			if ((i & 15u) != 0) continue; // reading the write-combined staging memory back is very slow
			const auto& job = m_jobs[i % Capacity];
			m_checked++;
			if (!check(job.destination, job.address, job.size, user)) m_wrong++;
		}
	}
	// The walk is over: the helpers may sleep.
	void Close() {
		if (!m_awake) return;
		m_awake = false;
		m_open.store(false, std::memory_order_seq_cst);
		const auto now = std::chrono::steady_clock::now();
		if (now - m_told < std::chrono::seconds(10)) return;
		m_told = now;
		std::fprintf(stderr, "[touch-reads] so far: %llu copies, %llu by the helpers", static_cast<unsigned long long>(m_pushed),
		             static_cast<unsigned long long>(m_helped.load(std::memory_order_relaxed)));
		if (CheckMode() != 0) {
			std::fprintf(stderr, " | checked %llu, wrong %llu", static_cast<unsigned long long>(m_checked), static_cast<unsigned long long>(m_wrong));
		}
		std::fprintf(stderr, "\n");
	}

private:
	static constexpr uint64_t Capacity = 4096, WakeAt = 6;

	bool Take(bool helper = false) {
		auto at = m_next.load(std::memory_order_acquire);
		do {
			if (at >= m_published.load(std::memory_order_acquire)) return false;
		} while (!m_next.compare_exchange_weak(at, at + 1, std::memory_order_acq_rel, std::memory_order_acquire));
		const auto job = m_jobs[at % Capacity]; // not reused before it is done: Push keeps within Capacity of the last wait
		if (CheckMode() != 2 || (at & 63u) != 48u) m_read(job.destination, job.address, job.size);
		_mm_sfence();
		if (helper) m_helped.fetch_add(1, std::memory_order_relaxed);
		m_done.fetch_add(1, std::memory_order_release);
		return true;
	}
	void Run() {
		Profiler::SetThreadName("TouchReads");
		Common::RaiseGpuThreadPriority();
		for (;;) {
			m_open.wait(false, std::memory_order_acquire);
			while (m_open.load(std::memory_order_acquire)) {
				if (!Take(true)) _mm_pause();
			}
			while (Take(true)) {}
		}
	}

	Read                      m_read;
	std::array<Job, Capacity> m_jobs {};
	uint64_t                  m_pushed = 0, m_base = 0, m_checked = 0, m_wrong = 0;
	bool                      m_awake = false;
	std::chrono::steady_clock::time_point m_told {};
	alignas(64) std::atomic<uint64_t> m_published {0};
	alignas(64) std::atomic<uint64_t> m_next {0};
	alignas(64) std::atomic<uint64_t> m_done {0};
	alignas(64) std::atomic<uint64_t> m_helped {0};
	alignas(64) std::atomic<bool>     m_open {false};
};

// Any submission: the copies of a walk in progress on this thread are done first (bufferCache.cpp).
void WaitTouchReads();

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_TOUCHREADS_H_
