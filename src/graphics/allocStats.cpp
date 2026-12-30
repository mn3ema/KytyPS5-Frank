// KYTY_FPS_LOG: heap allocations per second, next to the frame rate ([alloc] lines, renderDoc.cpp).
// Every C++ allocation of the process goes through these replacements of the global operator new
// and delete; they count into per-thread slots (a relaxed add on a line no other thread writes)
// and use malloc and free as the default ones do.

//
// v438zk (next-phase plan, C3): KYTY_ALLOC_SITES=<n> (off by default; 4096 is a good n). Every
// n-th allocation of a thread records the code addresses that asked for it (8 return addresses,
// no allocation, no lock) in a fixed table by call site; [alloc-site] lists the heaviest sites
// every 5 s with the [alloc] line (KYTY_FPS_LOG). A sample stands for n allocations of its
// thread. Names need the .pdb next to the exe (Common::HostAddressName).

#include "common/sampler.h" // Common::HostAddressName
#include "common/cachedGetenv.h"
#include "graphics/host_gpu/renderer/syncToggle.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string>
#if defined(_WIN32)
#include <malloc.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <intrin.h>
#include <mimalloc.h>
#else
#include <execinfo.h>
#include <x86intrin.h>
#endif

namespace Libs::Graphics {

// w254: new and delete timed on this thread between Begin and End ([rt-swap]).
struct HeapWatch {
	uint64_t ticks = 0, calls = 0, worst = 0;
};
constinit thread_local bool      t_heap_watch_on = false;
constinit thread_local HeapWatch t_heap_watch;
void HeapWatchBegin() {
	t_heap_watch    = {};
	t_heap_watch_on = true;
}
HeapWatch HeapWatchEnd() {
	t_heap_watch_on = false;
	return t_heap_watch;
}
uint64_t ThreadCyclesNow() {
#if defined(_WIN32)
	ULONG64 cycles = 0;
	QueryThreadCycleTime(GetCurrentThread(), &cycles);
	return cycles;
#else
	return 0;
#endif
}
struct HeapWatchCall {
	uint64_t start = 0;
	HeapWatchCall() {
		if (t_heap_watch_on) [[unlikely]] start = __rdtsc();
	}
	~HeapWatchCall() {
		if (start == 0) [[likely]] return;
		const uint64_t ticks = __rdtsc() - start;
		t_heap_watch.ticks += ticks;
		t_heap_watch.calls++;
		if (ticks > t_heap_watch.worst) t_heap_watch.worst = ticks;
	}
};

// w254: C++ allocations come from mimalloc (3rdparty/mimalloc, MIT): each thread has its own pages. The Windows heap is one for
// the whole process (~1 million calls a second), and the translation workers allocate and free millions of small blocks beside
// the command thread. KYTY_OWN_HEAP=0: malloc and free, as before. Decided at the first allocation, for the whole session.
#if defined(_WIN32)
// w258: only the threads that ask for it (HeapOwnThread: the GPU threads, the translation and pipeline workers). An idle thread
// keeps its freed pages until it allocates again, and there are over a hundred: 0.9 GB in use held 8-10 GB. KYTY_OWN_HEAP=2:
// every thread, as in w254.
static std::atomic<int> g_own_heap {0}; // 0: not decided, 1: malloc, 2: mimalloc for all, 3: for the threads that asked
constinit thread_local bool t_own_heap = false;
static bool HeapStatsOn();
static int  InitOwnHeap() {
	const char* value = std::getenv("KYTY_OWN_HEAP");
	const int   mode  = value != nullptr && value[0] == '0' ? 1 : value != nullptr && value[0] == '2' ? 2 : 3;
	if (mode >= 2) {
		const char* purge = std::getenv("KYTY_HEAP_PURGE_MS"); // w255: 1,000 kept 5-8 GB more than the Windows heap
		mi_option_set(mi_option_purge_delay, purge != nullptr ? std::atol(purge) : 100);
		mi_option_set(mi_option_arena_purge_mult, 1);
		if (HeapStatsOn()) mi_option_set(mi_option_visit_abandoned, 1); // w257
		mi_option_set(mi_option_abandoned_reclaim_on_free, 1); // blocks of threads that ended
	}
	g_own_heap.store(mode, std::memory_order_relaxed);
	return mode;
}
static bool HeapStatsOn();
static void CountLive(std::size_t size, int64_t sign);
static inline bool OwnHeap() {
	int mode = g_own_heap.load(std::memory_order_relaxed);
	if (mode == 0) [[unlikely]] mode = InitOwnHeap();
	return mode >= 2;
}
static inline bool OwnHeapHere() { // for new: this thread's come from mimalloc
	int mode = g_own_heap.load(std::memory_order_relaxed);
	if (mode == 0) [[unlikely]] mode = InitOwnHeap();
	return mode == 3 ? t_own_heap : mode == 2;
}
#endif

// w257, KYTY_HEAP_STATS=1 (a test): what new/delete has in use, by block size, whichever heap it is ([heap-live]), and what
// mimalloc holds for it ([heap-held]). Every minute.
static bool HeapStatsOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_HEAP_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
constexpr uint32_t LiveClasses = 7;
struct alignas(64) LiveCount {
	std::atomic<int64_t> bytes[LiveClasses] {}, blocks[LiveClasses] {};
};
static LiveCount             g_live_count[32];
static std::atomic<uint32_t> g_live_count_next {0};
static void CountLive(std::size_t size, int64_t sign) {
	static constexpr std::size_t limits[LiveClasses - 1] = {128, 1024, 16384, 131072, 1048576, 16777216};
	thread_local const uint32_t  shard = g_live_count_next.fetch_add(1, std::memory_order_relaxed) % 32u;
	uint32_t                     c     = 0;
	while (c < LiveClasses - 1 && size > limits[c]) c++;
	g_live_count[shard].bytes[c].fetch_add(sign * static_cast<int64_t>(size), std::memory_order_relaxed);
	g_live_count[shard].blocks[c].fetch_add(sign, std::memory_order_relaxed);
}
#if defined(_WIN32)
struct HeldArea {
	size_t committed = 0, used = 0, pages = 0;
};
static bool VisitArea(const mi_heap_t*, const mi_heap_area_t* area, void*, size_t, void* arg) {
	auto& held = *static_cast<HeldArea*>(arg);
	held.committed += area->committed;
	held.used += area->used * area->full_block_size;
	held.pages++;
	return true;
}
#endif
static void HeapStatsReport() {
	static const char* const names[LiveClasses] = {"<=128", "<=1K", "<=16K", "<=128K", "<=1M", "<=16M", ">16M"};
	int64_t                  total = 0, blocks = 0;
	std::string              text;
	for (uint32_t c = 0; c < LiveClasses; c++) {
		int64_t b = 0, n = 0;
		for (const auto& shard: g_live_count) {
			b += shard.bytes[c].load(std::memory_order_relaxed);
			n += shard.blocks[c].load(std::memory_order_relaxed);
		}
		total += b;
		blocks += n;
		char part[80];
		std::snprintf(part, sizeof(part), " %s:%lldMB/%lld", names[c], static_cast<long long>(b >> 20), static_cast<long long>(n));
		text += part;
	}
	std::fprintf(stderr, "[heap-live] %lld MB in %lld blocks |%s\n", static_cast<long long>(total >> 20), static_cast<long long>(blocks), text.c_str());
#if defined(_WIN32)
	if (OwnHeap()) {
		HeldArea ended, mine;
		mi_abandoned_visit_blocks(mi_subproc_main(), -1, false, VisitArea, &ended);
		mi_heap_visit_blocks(mi_heap_get_default(), false, VisitArea, &mine);
		std::fprintf(stderr, "[heap-held] of ended threads: %zu MB committed, %zu MB used, %zu pages | this worker: %zu MB, %zu MB used, %zu pages\n",
		             ended.committed >> 20u, ended.used >> 20u, ended.pages, mine.committed >> 20u, mine.used >> 20u, mine.pages);
		mi_stats_print_out([](const char* message, void*) { std::fputs(message, stderr); }, nullptr);
	}
#endif
}

// w255: this thread's free pages, and every arena's, go back to Windows. For background threads.
void HeapCollect() {
#if defined(_WIN32)
	if (OwnHeap()) mi_collect(true);
#endif
}
void HeapOwnThread() {
#if defined(_WIN32)
	t_own_heap = true;
#endif
}
void HeapReport() {
	if (HeapStatsOn()) HeapStatsReport();
#if defined(_WIN32)
	if (!OwnHeap()) return;
	size_t elapsed = 0, user = 0, system = 0, rss = 0, peak_rss = 0, commit = 0, peak_commit = 0, faults = 0;
	mi_process_info(&elapsed, &user, &system, &rss, &peak_rss, &commit, &peak_commit, &faults);
	std::fprintf(stderr, "[own-heap] process committed %zu MB (most %zu MB), working set %zu MB\n", commit >> 20u, peak_commit >> 20u, rss >> 20u);
#endif
}

namespace {
struct alignas(64) AllocSlot {
	std::atomic<uint64_t> count {0};
};
constexpr uint32_t        AllocSlots = 64;
AllocSlot                 g_alloc_slots[AllocSlots];
std::atomic<uint32_t>     g_alloc_next_slot {0};

// KYTY_ALLOC_SITES: the sampling interval; 0: off. Read at the first allocation, which can come
// before main: std::getenv allocates nothing.
uint32_t AllocSiteInterval() {
	static const uint32_t interval = [] {
		const char* value = KYTY_ENV("KYTY_ALLOC_SITES");
		const auto  n     = value != nullptr ? std::strtoul(value, nullptr, 10) : 0ul;
		return static_cast<uint32_t>(n > 0x40000000ul ? 0x40000000ul : n);
	}();
	return interval;
}

constexpr uint32_t SiteFrames = 10;
constexpr uint32_t SiteSlots  = 8192; // open addressing; a full table drops new sites (counted)
struct AllocSite {
	std::atomic<uint64_t> key {0}; // 0: free
	std::atomic<uint32_t> samples {0};
	std::atomic<uint64_t> bytes {0};
	void*                 frames[SiteFrames] {};
};
AllocSite             g_alloc_sites[SiteSlots];
std::atomic<uint32_t> g_alloc_site_dropped {0};
thread_local bool     t_alloc_site_busy = false; // the sample or the report itself allocating

void SampleAllocSite(std::size_t size) {
	if (t_alloc_site_busy) {
		return;
	}
	t_alloc_site_busy = true;
	void* frames[SiteFrames] {};
#if defined(_WIN32)
	// v438zl: from this function's caller on. Skipping three frames (this function, Allocate,
	// operator new) dropped the allocating function and its caller wherever those were inlined
	// (A6's rows began two calls up); the report leaves the allocator's own frames out by name.
	const auto count = RtlCaptureStackBackTrace(1, SiteFrames, frames, nullptr);
#else
	void*      raw[SiteFrames + 3] {};
	const auto got   = backtrace(raw, static_cast<int>(SiteFrames + 3));
	const auto count = static_cast<uint32_t>(got > 3 ? got - 3 : 0);
	for (uint32_t i = 0; i < count; i++) {
		frames[i] = raw[i + 3];
	}
#endif
	uint64_t key = 0xcbf29ce484222325ull;
	for (uint32_t i = 0; i < count; i++) {
		key = (key ^ reinterpret_cast<uintptr_t>(frames[i])) * 0x100000001b3ull;
	}
	key |= 1u; // never 0
	for (uint32_t probe = 0; probe < 64; probe++) {
		auto&    site     = g_alloc_sites[(key + probe) % SiteSlots];
		uint64_t expected = site.key.load(std::memory_order_acquire);
		if (expected == 0 && site.key.compare_exchange_strong(expected, key, std::memory_order_acq_rel)) {
			for (uint32_t i = 0; i < SiteFrames; i++) {
				site.frames[i] = frames[i]; // read only by the report, seconds later
			}
			expected = key;
		}
		if (expected == key) {
			site.samples.fetch_add(1, std::memory_order_relaxed);
			site.bytes.fetch_add(size, std::memory_order_relaxed);
			t_alloc_site_busy = false;
			return;
		}
	}
	g_alloc_site_dropped.fetch_add(1, std::memory_order_relaxed);
	t_alloc_site_busy = false;
}

// v445o (KYTY_ALLOC_COUNT_LOCAL; on by default since v445p, =0 turns it off; toggle mode "alloccount"): the count above is a
// locked add into one of 64 slots that more than 64 threads share, behind a guarded thread-local,
// on every operator new (0.31 ms a frame of the GPU thread in g450g). With the cut on a thread
// counts into a block only it writes (a load and a store, no lock prefix); the blocks are in a
// list AllocCountTotal walks. A block comes from malloc at its thread's first counted allocation
// and is never freed or reused: a thread that ended leaves its count in the total (64 bytes per
// thread ever started). The sampling countdown of KYTY_ALLOC_SITES is in the block too.
// The mode is decided at the first allocation, which can come before main: the toggle's mask and
// period are read from the environment without allocating (syncToggle.h), its state is one load.
struct alignas(64) AllocBlock {
	std::atomic<uint64_t> count {0}; // written by its thread only
	uint32_t              until_sample = 0;
	AllocBlock*           next         = nullptr;
};
std::atomic<AllocBlock*>          g_alloc_blocks {nullptr};
constinit thread_local AllocBlock* t_alloc_block = nullptr;
enum : int { AllocModeUnknown = 0, AllocModeShared = 1, AllocModeLocal = 2, AllocModeToggled = 3 };
std::atomic<int> g_alloc_mode {AllocModeUnknown};

int InitAllocMode() {
	// v445p: on by default (KYTY_ALLOC_COUNT_LOCAL=0: the shared slots); a toggled mode overrides
	// the switch. The default is decided here: this runs at the first allocation, before main
	// applies its table of defaults to the environment.
	const char* value = KYTY_ENV("KYTY_ALLOC_COUNT_LOCAL");
	int         mode  = value != nullptr && value[0] == '0' ? AllocModeShared : AllocModeLocal;
	if (SyncToggle::AllocCountConfigured()) {
		mode = AllocModeToggled;
	}
	g_alloc_mode.store(mode, std::memory_order_relaxed); // every thread computes the same value
	return mode;
}

AllocBlock* CreateAllocBlock() {
	void* memory = nullptr;
#if defined(_WIN32)
	memory = _aligned_malloc(sizeof(AllocBlock), alignof(AllocBlock));
#else
	memory = std::aligned_alloc(alignof(AllocBlock), sizeof(AllocBlock));
#endif
	if (memory == nullptr) {
		return nullptr;
	}
	auto* block         = new (memory) AllocBlock(); // placement: no allocation
	block->until_sample = AllocSiteInterval();
	block->next         = g_alloc_blocks.load(std::memory_order_relaxed);
	while (!g_alloc_blocks.compare_exchange_weak(block->next, block, std::memory_order_release,
	                                             std::memory_order_relaxed)) {
	}
	t_alloc_block = block;
	return block;
}

inline void CountAlloc(std::size_t size) {
	int mode = g_alloc_mode.load(std::memory_order_relaxed);
	if (mode == AllocModeUnknown) [[unlikely]] {
		mode = InitAllocMode();
	}
	if (mode == AllocModeLocal ||
	    (mode == AllocModeToggled && SyncToggle::State().load(std::memory_order_relaxed))) {
		auto* block = t_alloc_block;
		if (block == nullptr) [[unlikely]] {
			block = CreateAllocBlock();
		}
		if (block != nullptr) [[likely]] {
			block->count.store(block->count.load(std::memory_order_relaxed) + 1u, std::memory_order_relaxed);
			if (block->until_sample != 0 && --block->until_sample == 0) {
				block->until_sample = AllocSiteInterval();
				SampleAllocSite(size);
			}
			return;
		}
	}
	thread_local AllocSlot* slot =
	    &g_alloc_slots[g_alloc_next_slot.fetch_add(1, std::memory_order_relaxed) % AllocSlots];
	slot->count.fetch_add(1, std::memory_order_relaxed);
	thread_local uint32_t until_sample = AllocSiteInterval(); // 0: off
	if (until_sample != 0 && --until_sample == 0) {
		until_sample = AllocSiteInterval();
		SampleAllocSite(size);
	}
}

// w185, KYTY_LIVE_SITES=1 (a test): what is allocated and not freed, by call site: every block of 64 KB or more, and
// of the smaller ones one per 64 KB a thread allocates, counted as 64 KB. [live-site] every 30 s (LiveSitesReport).
bool LiveSitesOn() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_LIVE_SITES");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
constexpr uint32_t LiveSlots = 1u << 21u, LiveSiteSlots = 1u << 18u, LiveProbes = 48;
struct LiveBlock {
	std::atomic<uintptr_t> pointer {0};
	uint32_t               site  = 0;
	uint64_t               bytes = 0;
};
struct LiveSite {
	std::atomic<uint64_t> key {0};
	std::atomic<int64_t>  bytes {0}, count {0};
	void*                 frames[SiteFrames] {};
};
LiveBlock*            g_live_blocks = nullptr;
LiveSite*             g_live_sites  = nullptr;
std::atomic<uint64_t> g_live_lost {0};
std::atomic<int>      g_live_ready {0};
constinit thread_local int64_t t_live_left = 65536;
constinit thread_local bool    t_live_busy = false;

uint32_t LiveHash(uintptr_t p) { return static_cast<uint32_t>((static_cast<uint64_t>(p >> 4u) * 0x9e3779b97f4a7c15ull) >> 43u); }

void LiveAdd(void* p, std::size_t size, bool driver = false) {
	uint64_t weight = size;
	if (size < 65536) {
		t_live_left -= static_cast<int64_t>(size);
		if (t_live_left > 0) return;
		t_live_left = 65536;
		weight      = 65536;
	}
	if (t_live_busy) return;
	t_live_busy = true;
	if (int expected = 0; g_live_ready.compare_exchange_strong(expected, 1)) {
		g_live_sites  = static_cast<LiveSite*>(std::calloc(LiveSiteSlots, sizeof(LiveSite)));
		g_live_blocks = static_cast<LiveBlock*>(std::calloc(LiveSlots, sizeof(LiveBlock)));
		g_live_ready.store(2);
	}
	if (g_live_ready.load() == 2) {
		void* frames[SiteFrames] {};
#if defined(_WIN32)
		uint32_t count = 0;
		if (driver) { // w201: the emulator's own frames behind a driver's allocation
			static const auto exe = reinterpret_cast<uintptr_t>(GetModuleHandleW(nullptr));
			static const auto end = exe + reinterpret_cast<const IMAGE_NT_HEADERS*>(exe + reinterpret_cast<const IMAGE_DOS_HEADER*>(exe)->e_lfanew)->OptionalHeader.SizeOfImage;
			void*      deep[62] {};
			const auto got = RtlCaptureStackBackTrace(3, 62, deep, nullptr);
			for (uint32_t i = 0; i < got && count < SiteFrames; i++) {
				const auto at = reinterpret_cast<uintptr_t>(deep[i]);
				if (at >= exe && at < end) frames[count++] = deep[i];
			}
			if (count == 0) { // a thread of the driver's own
				for (uint32_t i = 0; i < got && count < 3; i++) frames[count++] = deep[i];
			}
		} else {
			count = RtlCaptureStackBackTrace(2, SiteFrames, frames, nullptr);
		}
#else
		const uint32_t count = 0;
#endif
		uint64_t key = 0xcbf29ce484222325ull;
		for (uint32_t i = 0; i < std::min<uint32_t>(count, 7u); i++) key = (key ^ reinterpret_cast<uintptr_t>(frames[i])) * 0x100000001b3ull;
		key |= 1u;
		uint32_t site = UINT32_MAX;
		for (uint32_t probe = 0; probe < 64 && site == UINT32_MAX; probe++) {
			const auto at       = static_cast<uint32_t>((key + probe) % LiveSiteSlots);
			uint64_t   expected = 0;
			if (g_live_sites[at].key.compare_exchange_strong(expected, key)) {
				for (uint32_t i = 0; i < SiteFrames; i++) g_live_sites[at].frames[i] = frames[i];
				expected = key;
			}
			if (expected == key) site = at;
		}
		bool kept = false;
		for (uint32_t probe = 0; site != UINT32_MAX && probe < LiveProbes && !kept; probe++) {
			auto&     block    = g_live_blocks[(LiveHash(reinterpret_cast<uintptr_t>(p)) + probe) % LiveSlots];
			uintptr_t expected = 0;
			if (block.pointer.load(std::memory_order_relaxed) == 0 && block.pointer.compare_exchange_strong(expected, 1)) {
				block.site  = site;
				block.bytes = weight;
				block.pointer.store(reinterpret_cast<uintptr_t>(p), std::memory_order_release);
				g_live_sites[site].bytes.fetch_add(static_cast<int64_t>(weight), std::memory_order_relaxed);
				g_live_sites[site].count.fetch_add(1, std::memory_order_relaxed);
				kept = true;
			}
		}
		if (!kept) g_live_lost.fetch_add(weight, std::memory_order_relaxed);
	}
	t_live_busy = false;
}

void LiveRemove(void* p) {
	if (p == nullptr || g_live_ready.load(std::memory_order_relaxed) != 2) return;
	const auto address = reinterpret_cast<uintptr_t>(p);
	for (uint32_t probe = 0; probe < LiveProbes; probe++) {
		auto& block = g_live_blocks[(LiveHash(address) + probe) % LiveSlots];
		if (block.pointer.load(std::memory_order_acquire) == address) {
			auto& site = g_live_sites[block.site];
			site.bytes.fetch_sub(static_cast<int64_t>(block.bytes), std::memory_order_relaxed);
			site.count.fetch_sub(1, std::memory_order_relaxed);
			block.pointer.store(0, std::memory_order_release);
			return;
		}
	}
}

#if defined(_WIN32)
// w201, KYTY_DRIVER_SITES=1 (a test, with KYTY_LIVE_SITES=1): what the graphics driver itself holds. Its modules' imports
// of the heap functions are pointed at these; [driver-heap] and [live-site] rows with "driver:".
std::atomic<int64_t> g_driver_bytes {0}, g_driver_blocks {0};
decltype(&HeapAlloc)   g_heap_alloc   = nullptr;
decltype(&HeapFree)    g_heap_free    = nullptr;
decltype(&HeapReAlloc) g_heap_realloc = nullptr;
void DriverAdd(HANDLE heap, void* p) {
	if (p == nullptr) return;
	const auto size = HeapSize(heap, 0, p);
	g_driver_bytes.fetch_add(static_cast<int64_t>(size), std::memory_order_relaxed);
	g_driver_blocks.fetch_add(1, std::memory_order_relaxed);
	LiveAdd(p, size, true);
}
void DriverRemove(HANDLE heap, void* p) {
	if (p == nullptr) return;
	g_driver_bytes.fetch_sub(static_cast<int64_t>(HeapSize(heap, 0, p)), std::memory_order_relaxed);
	g_driver_blocks.fetch_sub(1, std::memory_order_relaxed);
	LiveRemove(p);
}
LPVOID WINAPI DriverHeapAlloc(HANDLE heap, DWORD flags, SIZE_T size) {
	void* p = g_heap_alloc(heap, flags, size);
	DriverAdd(heap, p);
	return p;
}
BOOL WINAPI DriverHeapFree(HANDLE heap, DWORD flags, LPVOID p) {
	DriverRemove(heap, p);
	return g_heap_free(heap, flags, p);
}
LPVOID WINAPI DriverHeapReAlloc(HANDLE heap, DWORD flags, LPVOID p, SIZE_T size) {
	DriverRemove(heap, p);
	void* moved = g_heap_realloc(heap, flags, p, size);
	DriverAdd(heap, moved != nullptr ? moved : p);
	return moved;
}
void HookDriverHeap() {
	const auto kernel = GetModuleHandleW(L"kernel32.dll");
	g_heap_alloc   = reinterpret_cast<decltype(&HeapAlloc)>(GetProcAddress(kernel, "HeapAlloc"));
	g_heap_free    = reinterpret_cast<decltype(&HeapFree)>(GetProcAddress(kernel, "HeapFree"));
	g_heap_realloc = reinterpret_cast<decltype(&HeapReAlloc)>(GetProcAddress(kernel, "HeapReAlloc"));
	HMODULE modules[512] {};
	DWORD   needed = 0;
	if (!EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &needed)) return;
	for (DWORD i = 0; i < std::min<DWORD>(needed / sizeof(HMODULE), 512); i++) {
		char name[MAX_PATH] {};
		GetModuleBaseNameA(GetCurrentProcess(), modules[i], name, sizeof(name));
		if ((name[0] | 32) != 'n' || (name[1] | 32) != 'v') continue;
		const auto  base = reinterpret_cast<uintptr_t>(modules[i]);
		const auto* nt   = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + reinterpret_cast<const IMAGE_DOS_HEADER*>(base)->e_lfanew);
		const auto& dir  = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
		if (dir.VirtualAddress == 0) continue;
		int hooked = 0;
		for (auto* import = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress); import->Name != 0; import++) {
			for (auto* slot = reinterpret_cast<void**>(base + import->FirstThunk); *slot != nullptr; slot++) {
				void* with = *slot == reinterpret_cast<void*>(g_heap_alloc)     ? reinterpret_cast<void*>(&DriverHeapAlloc)
				             : *slot == reinterpret_cast<void*>(g_heap_free)    ? reinterpret_cast<void*>(&DriverHeapFree)
				             : *slot == reinterpret_cast<void*>(g_heap_realloc) ? reinterpret_cast<void*>(&DriverHeapReAlloc)
				                                                                : nullptr;
				DWORD old = 0;
				if (with == nullptr || !VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &old)) continue;
				*slot = with;
				VirtualProtect(slot, sizeof(void*), old, &old);
				hooked++;
			}
		}
		if (hooked != 0) std::fprintf(stderr, "[driver-heap] watching %s (%d functions)\n", name, hooked);
	}
}
void DriverHeapReport() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_DRIVER_SITES");
		return value != nullptr && value[0] == '1';
	}();
	if (!on) return;
	HookDriverHeap(); // modules that came since
	uint64_t used = 0, committed = 0, largest = 0;
	HANDLE   heaps[256] {};
	const auto count = std::min<DWORD>(GetProcessHeaps(256, heaps), 256);
	for (DWORD i = 0; i < count; i++) {
		HEAP_SUMMARY summary {};
		summary.cb = sizeof(summary);
		if (HeapSummary(heaps[i], 0, &summary)) {
			used += summary.cbAllocated;
			committed += summary.cbCommitted;
			largest = std::max<uint64_t>(largest, summary.cbCommitted);
		}
	}
	std::fprintf(stderr, "[driver-heap] the driver holds %lld MB in %lld blocks | all %lu heaps: used %llu MB, committed %llu MB, largest heap %llu MB\n",
	             static_cast<long long>(g_driver_bytes.load() >> 20), static_cast<long long>(g_driver_blocks.load()), count,
	             static_cast<unsigned long long>(used >> 20u), static_cast<unsigned long long>(committed >> 20u),
	             static_cast<unsigned long long>(largest >> 20u));
}
#else
void DriverHeapReport() {}
#endif

void Release(void* p) {
	if (LiveSitesOn()) [[unlikely]] LiveRemove(p);
	const HeapWatchCall watch;
#if defined(_WIN32)
	if (p == nullptr) return;
	if (HeapStatsOn()) [[unlikely]] CountLive(OwnHeap() && mi_is_in_heap_region(p) ? mi_usable_size(p) : _msize(p), -1);
	if (OwnHeap() && mi_is_in_heap_region(p)) [[likely]] { // (a block a runtime DLL allocated is not ours)
		mi_free(p);
		return;
	}
#endif
	std::free(p);
}

void* Allocate(std::size_t size) {
	CountAlloc(size);
	for (;;) {
		void* p;
		{
			const HeapWatchCall watch;
#if defined(_WIN32)
			p = OwnHeapHere() ? mi_malloc(size != 0 ? size : 1) : std::malloc(size != 0 ? size : 1);
#else
			p = std::malloc(size != 0 ? size : 1);
#endif
		}
		if (p != nullptr) {
			if (LiveSitesOn()) [[unlikely]] LiveAdd(p, size);
#if defined(_WIN32)
			if (HeapStatsOn()) [[unlikely]] CountLive(OwnHeap() && mi_is_in_heap_region(p) ? mi_usable_size(p) : _msize(p), 1);
#endif
			return p;
		}
		if (auto handler = std::get_new_handler(); handler != nullptr) {
			handler();
		} else {
			std::abort(); // out of memory
		}
	}
}

void* AllocateAligned(std::size_t size, std::align_val_t alignment) {
	CountAlloc(size);
	const auto align = static_cast<std::size_t>(alignment);
	for (;;) {
#if defined(_WIN32)
		void* p = OwnHeapHere() ? mi_malloc_aligned(size != 0 ? size : 1, align) : _aligned_malloc(size != 0 ? size : 1, align);
#else
		void* p = std::aligned_alloc(align, ((size != 0 ? size : 1) + align - 1) / align * align);
#endif
		if (p != nullptr) {
			if (LiveSitesOn()) [[unlikely]] LiveAdd(p, size);
			return p;
		}
		if (auto handler = std::get_new_handler(); handler != nullptr) {
			handler();
		} else {
			std::abort(); // out of memory
		}
	}
}

void FreeAligned(void* p) {
	if (LiveSitesOn()) [[unlikely]] LiveRemove(p);
#if defined(_WIN32)
	if (p == nullptr) return;
	if (OwnHeap() && mi_is_in_heap_region(p)) {
		mi_free(p);
		return;
	}
	_aligned_free(p);
#else
	std::free(p);
#endif
}
} // namespace

uint64_t AllocCountTotal() {
	uint64_t total = 0;
	for (const auto& slot: g_alloc_slots) {
		total += slot.count.load(std::memory_order_relaxed);
	}
	for (const auto* block = g_alloc_blocks.load(std::memory_order_acquire); block != nullptr;
	     block             = block->next) {
		total += block->count.load(std::memory_order_relaxed);
	}
	return total;
}

// v445o (2): of the total, what was counted in thread-owned blocks ([cut-hits], sync.cpp).
uint64_t AllocCountLocalTotal() {
	uint64_t total = 0;
	for (const auto* block = g_alloc_blocks.load(std::memory_order_acquire); block != nullptr;
	     block             = block->next) {
		total += block->count.load(std::memory_order_relaxed);
	}
	return total;
}

// [alloc-site]: the sites sampled since the last call, heaviest first (KYTY_ALLOC_SITES). Called
// with the [alloc] line; counts start over, the sites stay.
void AllocSitesReport(double elapsed) {
	const auto interval = AllocSiteInterval();
	if (interval == 0 || elapsed <= 0.0) {
		return;
	}
	t_alloc_site_busy = true; // the report's own allocations are not sampled
	struct Row {
		uint32_t samples;
		uint64_t bytes;
		uint32_t index;
	};
	std::array<Row, 16> top {};
	uint64_t            total = 0;
	uint32_t            sites = 0;
	for (uint32_t i = 0; i < SiteSlots; i++) {
		auto& site = g_alloc_sites[i];
		if (site.key.load(std::memory_order_acquire) == 0) {
			continue;
		}
		const Row row {site.samples.exchange(0, std::memory_order_relaxed), site.bytes.exchange(0, std::memory_order_relaxed), i};
		if (row.samples == 0) {
			continue;
		}
		total += row.samples;
		sites++;
		auto least = std::min_element(top.begin(), top.end(), [](const Row& a, const Row& b) { return a.samples < b.samples; });
		if (row.samples > least->samples) {
			*least = row;
		}
	}
	std::sort(top.begin(), top.end(), [](const Row& a, const Row& b) { return a.samples > b.samples; });
	std::fprintf(stderr, "[alloc-site] %.1f s: %llu samples (one per %u allocations of a thread, ~%.0f allocations/s) at %u sites, %u dropped (table full)\n",
	             elapsed, static_cast<unsigned long long>(total), interval,
	             static_cast<double>(total) * interval / elapsed, sites, g_alloc_site_dropped.exchange(0, std::memory_order_relaxed));
	for (const auto& row: top) {
		if (row.samples == 0) {
			break;
		}
		std::string names;
		for (const auto* frame: g_alloc_sites[row.index].frames) {
			if (frame == nullptr) {
				break;
			}
			auto name = Common::HostAddressName(frame);
			if (names.empty() && (name.find("operator new") != std::string::npos ||
			                      name.find("Allocate") != std::string::npos ||
			                      name.find("SampleAllocSite") != std::string::npos ||
			                      name.find("CountAlloc") != std::string::npos)) {
				continue; // the allocator itself
			}
			if (name.empty()) {
				char text[32];
				std::snprintf(text, sizeof(text), " %p", frame);
				name = text;
			}
			names += names.empty() ? "" : " <-";
			names += name;
		}
		std::fprintf(stderr, "[alloc-site]   %5.1f %%  ~%.0f/s  avg %llu B |%s\n",
		             total != 0 ? 100.0 * row.samples / static_cast<double>(total) : 0.0,
		             static_cast<double>(row.samples) * interval / elapsed,
		             static_cast<unsigned long long>(row.bytes / row.samples), names.c_str());
	}
	t_alloc_site_busy = false;
}

void LiveSitesReport() {
	if (!LiveSitesOn() || g_live_ready.load() != 2) {
		return;
	}
	t_live_busy = true;
	DriverHeapReport(); // w201
	std::array<std::pair<int64_t, uint32_t>, 40> top {};
	int64_t total = 0;
	for (uint32_t i = 0; i < LiveSiteSlots; i++) {
		const auto bytes = g_live_sites[i].bytes.load(std::memory_order_relaxed);
		total += bytes;
		auto least = std::min_element(top.begin(), top.end());
		if (bytes > least->first) *least = {bytes, i};
	}
	std::sort(top.rbegin(), top.rend());
	std::fprintf(stderr, "[live-site] total %lld MB (not tracked %llu MB)\n", static_cast<long long>(total >> 20),
	             static_cast<unsigned long long>(g_live_lost.load() >> 20u));
	for (const auto& [bytes, index]: top) {
		if (bytes < (4 << 20)) break;
		std::string names;
		for (const auto* frame: g_live_sites[index].frames) {
			if (frame == nullptr) break;
			auto name = Common::HostAddressName(frame);
			if (name.empty()) {
				char text[32];
				std::snprintf(text, sizeof(text), "%p", frame);
				name = text;
			}
			if (names.empty() && (name.find("operator new") != std::string::npos || name.find("Allocate") != std::string::npos)) continue;
			names += names.empty() ? "" : " <- ";
			names += name.substr(0, 110);
		}
		std::fprintf(stderr, "[live-site] %6lld MB in %lld | %s\n", static_cast<long long>(bytes >> 20),
		             static_cast<long long>(g_live_sites[index].count.load()), names.c_str());
	}
	t_live_busy = false;
}

} // namespace Libs::Graphics

using Libs::Graphics::Release;
using Libs::Graphics::Allocate;
using Libs::Graphics::AllocateAligned;
using Libs::Graphics::FreeAligned;

void* operator new(std::size_t size) { return Allocate(size); }
void* operator new[](std::size_t size) { return Allocate(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return Allocate(size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return Allocate(size); }
void* operator new(std::size_t size, std::align_val_t alignment) { return AllocateAligned(size, alignment); }
void* operator new[](std::size_t size, std::align_val_t alignment) { return AllocateAligned(size, alignment); }
void* operator new(std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept {
	return AllocateAligned(size, alignment);
}
void* operator new[](std::size_t size, std::align_val_t alignment, const std::nothrow_t&) noexcept {
	return AllocateAligned(size, alignment);
}
void operator delete(void* p) noexcept { Release(p); }
void operator delete[](void* p) noexcept { Release(p); }
void operator delete(void* p, std::size_t) noexcept { Release(p); }
void operator delete[](void* p, std::size_t) noexcept { Release(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { Release(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { Release(p); }
void operator delete(void* p, std::align_val_t) noexcept { FreeAligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { FreeAligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { FreeAligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { FreeAligned(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { FreeAligned(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { FreeAligned(p); }
