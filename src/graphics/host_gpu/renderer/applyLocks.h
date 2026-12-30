#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYLOCKS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYLOCKS_H_

// v477 P3a (parallel apply, docs/parallel_apply_design_20261127.md; Mac 11-28: "start the design
// work tonight"). KYTY_APPLY_LOCKS=1 (diagnostics only, no behaviour change; run it with
// KYTY_ASYNC_THREAD=1 so two translating threads share the renderer mutex):
//  - every CpuCost::Phase name maps to a subsystem (buffers, images, descriptors, tracker,
//    programs, render state, other); each thread keeps its current subsystem;
//  - while a thread holds the renderer mutex, its time is added to its current subsystem
//    ("hold" per thread kind: graphics / async);
//  - when a thread waits for the renderer mutex, the holder's subsystem at the start of the wait
//    and the waiter's first subsystem after it got the mutex are noted: the wait is put in the cell
//    [holder subsystem][waiter subsystem]. Waits on the diagonal would remain with one lock per
//    subsystem; off-diagonal waits are what per-subsystem locks would remove.
// [apply-locks] every 10 s. Off: one load of a static bool per phase and per lock.

#include <atomic>
#include "common/cachedGetenv.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>
#include <algorithm>

namespace Libs::Graphics::ApplyLocks {

enum Sub : uint32_t { Other = 0, Buffers, Images, Descriptors, Tracker, Programs, RenderState, SubCount };

inline bool On() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_APPLY_LOCKS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

namespace Detail {

inline uint64_t Ns() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

inline Sub Classify(const char* name) {
	const auto has = [name](const char* s) { return std::strstr(name, s) != nullptr; };
	if (has("Bda") || has("PageWatchers") || has("Protect") || has("Tracker")) return Tracker;
	if (has("Image") || has("Texture") || has("RenderTargets")) return Images;
	if (has("Buffer") || has("Rebind") || has("Obtain") || has("Sync") || has("Written")) return Buffers;
	if (has("CommitBindings") || has("Descriptor") || has("PrepareBindings")) return Descriptors;
	if (has("Program") || has("Pipeline")) return Programs;
	if (has("RenderState")) return RenderState;
	return Other;
}

struct Cache {
	const char* names[64] {};
	Sub         subs[64] {};
};

struct Global {
	std::atomic<uint32_t> holder_sub {Other};
	std::atomic<const char*> holder_name {nullptr}; // v478: innermost phase of the holder
	std::map<std::pair<const char*, const char*>, uint64_t> pairs; // v478: [holder phase, waiter phase] ns
	std::map<std::pair<int, const char*>, uint64_t>         holds; // v478: [async, innermost phase] ns
	std::mutex            mutex;
	uint64_t              hold[2][SubCount] {};     // [graphics=0 / async=1][sub] ns
	uint64_t              wait[SubCount][SubCount] {}; // [holder][waiter] ns
	uint64_t              waits = 0, wait_ns = 0;
	uint64_t              last  = Ns();
};
inline Global& G() {
	static Global g;
	return g;
}

struct Thread {
	const char* names[32] {};
	const char* name         = nullptr; // innermost phase
	const char* pending_name = nullptr;
	std::map<std::pair<const char*, const char*>, uint64_t> pairs;
	std::map<const char*, uint64_t>                         holds;
	Sub      stack[32] {};
	uint32_t depth       = 0;
	Sub      current     = Other;
	bool     holding     = false;
	bool     async       = false;
	uint64_t since       = 0; // start of the current (sub, holding) interval
	uint64_t pending_ns  = 0; // a wait not attributed yet
	Sub      pending_sub = Other;
	uint64_t hold[SubCount] {};
	uint64_t wait[SubCount][SubCount] {};
	uint64_t waits = 0, wait_ns = 0;
	uint64_t flushed = 0;
	uint64_t since_name = 0;
	bool     pending_name_set = false;
	uint64_t pending_name_ns  = 0;
	Cache    cache;
};
inline Thread& T() {
	static thread_local Thread t;
	return t;
}

inline void Flush(Thread& t, uint64_t now) {
	if (now - t.flushed < 1'000'000'000ull) return;
	t.flushed = now;
	auto&           g = G();
	std::lock_guard lock(g.mutex);
	for (uint32_t s = 0; s < SubCount; s++) {
		g.hold[t.async ? 1 : 0][s] += t.hold[s];
		t.hold[s] = 0;
		for (uint32_t w = 0; w < SubCount; w++) {
			g.wait[s][w] += t.wait[s][w];
			t.wait[s][w] = 0;
		}
	}
	for (const auto& [k, v]: t.pairs) g.pairs[k] += v;
	t.pairs.clear();
	for (const auto& [k, v]: t.holds) g.holds[{t.async ? 1 : 0, k}] += v;
	t.holds.clear();
	g.waits += t.waits;
	g.wait_ns += t.wait_ns;
	t.waits = t.wait_ns = 0;
	if (now - g.last < 10'000'000'000ull) return;
	const double s = static_cast<double>(now - g.last) / 1e9;
	g.last         = now;
	static const char* names[SubCount] = {"other", "buffers", "images", "descriptors", "tracker", "programs", "render-state"};
	char line[1024];
	int  n = std::snprintf(line, sizeof(line), "[apply-locks] %.1f s: renderer-mutex waits %.0f/s, %.1f ms/s | hold ms/s (graphics / async):",
	                       s, static_cast<double>(g.waits) / s, static_cast<double>(g.wait_ns) / 1e6 / s);
	for (uint32_t i = 0; i < SubCount; i++) {
		n += std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), " %s %.1f/%.1f;", names[i],
		                   static_cast<double>(g.hold[0][i]) / 1e6 / s, static_cast<double>(g.hold[1][i]) / 1e6 / s);
	}
	std::fprintf(stderr, "%s\n", line);
	double diag = 0, off = 0;
	for (uint32_t h = 0; h < SubCount; h++) {
		n = std::snprintf(line, sizeof(line), "[apply-locks]   wait ms/s, holder %-12s -> waiter:", names[h]);
		bool any = false;
		for (uint32_t w = 0; w < SubCount; w++) {
			const double ms = static_cast<double>(g.wait[h][w]) / 1e6 / s;
			(h == w ? diag : off) += ms;
			if (ms >= 0.05) {
				any = true;
				n += std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), " %s %.2f;", names[w], ms);
			}
		}
		if (any) std::fprintf(stderr, "%s\n", line);
	}
	std::fprintf(stderr, "[apply-locks]   same subsystem (would remain) %.2f ms/s, different (per-subsystem locks would remove) %.2f ms/s\n",
	             diag, off);
	{
		const auto nm = [](const char* p) { return p != nullptr ? p : "(none)"; };
		std::vector<std::pair<uint64_t, std::pair<const char*, const char*>>> top;
		for (const auto& [k, v]: g.pairs) top.emplace_back(v, k);
		std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
		for (size_t i = 0; i < top.size() && i < 14; i++) {
			std::fprintf(stderr, "[apply-locks]   pair %6.2f ms/s: holder in %s, waiter then in %s\n",
			             static_cast<double>(top[i].first) / 1e6 / s, nm(top[i].second.first), nm(top[i].second.second));
		}
		std::vector<std::pair<uint64_t, std::pair<int, const char*>>> htop;
		for (const auto& [k, v]: g.holds) htop.emplace_back(v, k);
		std::sort(htop.begin(), htop.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
		for (size_t i = 0; i < htop.size() && i < 14; i++) {
			std::fprintf(stderr, "[apply-locks]   hold %6.2f ms/s (%s) innermost phase %s\n",
			             static_cast<double>(htop[i].first) / 1e6 / s, htop[i].second.first != 0 ? "async" : "graphics",
			             nm(htop[i].second.second));
		}
		g.pairs.clear();
		g.holds.clear();
	}
	for (auto& k: g.hold)
		for (auto& v: k) v = 0;
	for (auto& k: g.wait)
		for (auto& v: k) v = 0;
	g.waits = g.wait_ns = 0;
}

inline void Switch(Thread& t, Sub next, uint64_t now) {
	if (t.holding) t.hold[t.current] += now - t.since;
	t.since   = now;
	t.current = next;
	if (t.holding) G().holder_sub.store(next, std::memory_order_relaxed);
	if (t.pending_ns != 0 && t.holding) {
		t.wait[t.pending_sub][next] += t.pending_ns;
		t.pending_ns = 0;
	}
}

inline void NameSwitch(Thread& t, const char* next, uint64_t now) {
	if (t.holding) t.holds[t.name] += now - t.since_name;
	t.since_name = now;
	t.name       = next;
	if (t.holding) G().holder_name.store(next, std::memory_order_relaxed);
	if (t.pending_name_set && t.holding) {
		t.pairs[{t.pending_name, next}] += t.pending_name_ns;
		t.pending_name_set = false;
	}
}

} // namespace Detail

// CpuCost::Phase constructor / destructor.
inline void Push(const char* name) {
	auto& t = Detail::T();
	Sub   sub = Other;
	bool  hit = false;
	for (uint32_t i = 0; i < 64 && t.cache.names[i] != nullptr; i++) {
		if (t.cache.names[i] == name) {
			sub = t.cache.subs[i];
			hit = true;
			break;
		}
	}
	if (!hit) {
		sub = Detail::Classify(name);
		for (uint32_t i = 0; i < 64; i++) {
			if (t.cache.names[i] == nullptr) {
				t.cache.names[i] = name;
				t.cache.subs[i]  = sub;
				break;
			}
		}
	}
	if (sub == Other) sub = t.current; // unclassified phases inherit
	if (t.depth < 32) {
		t.stack[t.depth] = t.current;
		t.names[t.depth] = t.name;
	}
	t.depth++;
	const auto now = Detail::Ns();
	if (sub != t.current) Detail::Switch(t, sub, now);
	Detail::NameSwitch(t, name, now);
}
inline void Pop() {
	auto& t = Detail::T();
	if (t.depth == 0) return;
	t.depth--;
	const Sub   prev      = t.depth < 32 ? t.stack[t.depth] : t.current;
	const char* prev_name = t.depth < 32 ? t.names[t.depth] : t.name;
	const auto  now       = Detail::Ns();
	if (prev != t.current) Detail::Switch(t, prev, now);
	if (prev_name != t.name) Detail::NameSwitch(t, prev_name, now);
}

// RenderContext::LockRenderer / UnlockRenderer, at depth 0 -> 1 and 1 -> 0.
inline uint32_t HolderSub() {
	return Detail::G().holder_sub.load(std::memory_order_relaxed);
}
inline const char* HolderName() {
	return Detail::G().holder_name.load(std::memory_order_relaxed);
}
inline void Acquired(bool async, uint64_t waited_ns, uint32_t holder_sub, const char* holder_name = nullptr) {
	auto&      t   = Detail::T();
	const auto now = Detail::Ns();
	t.async        = async;
	t.holding      = true;
	t.since        = now;
	t.since_name   = now;
	Detail::G().holder_sub.store(t.current, std::memory_order_relaxed);
	Detail::G().holder_name.store(t.name, std::memory_order_relaxed);
	if (waited_ns != 0) {
		t.pending_name_set = true;
		t.pending_name     = holder_name;
		t.pending_name_ns  = waited_ns;
		t.waits++;
		t.wait_ns += waited_ns;
		t.pending_ns  = waited_ns;
		t.pending_sub = static_cast<Sub>(holder_sub < SubCount ? holder_sub : Other);
	}
}
inline void Released() {
	auto&      t   = Detail::T();
	const auto now = Detail::Ns();
	if (t.holding) t.hold[t.current] += now - t.since;
	if (t.holding) t.holds[t.name] += now - t.since_name;
	if (t.pending_name_set) {
		t.pairs[{t.pending_name, t.name}] += t.pending_name_ns;
		t.pending_name_set = false;
	}
	if (t.pending_ns != 0) { // no phase began while held: attribute to the current one
		t.wait[t.pending_sub][t.current] += t.pending_ns;
		t.pending_ns = 0;
	}
	t.holding = false;
	t.since   = now;
	Detail::Flush(t, now);
}

} // namespace Libs::Graphics::ApplyLocks

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYLOCKS_H_ */
