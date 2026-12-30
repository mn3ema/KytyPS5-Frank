#include "loader/cleanLoads.h"

#include "common/abi.h"
#include "common/cachedGetenv.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/pageManager.h"
#include "kernel/memory.h"
#include "loader/cleanLoads.inc"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>

// w239, KYTY_CLEAN_LOADS. A page that holds GPU-written bytes has no access for the game, and a load
// of its other bytes traps and is emulated from the backing store (runtimeLinker.cpp, "f-clean").
// Eleven instructions of Marvel's Wolverine make about four fifths of those traps in the big fight.
// They are replaced by jumps to code behind the game's own (gen.py) that asks first: a page that is
// not read-watched is read as before; bytes the emulated load would have been given are read from the
// backing store without the trap; anything else is read at the game's address and traps as before.
// 0 off, 1 on, 2 check (also read the game's address, which traps, and compare), 3 the same with a
// wrong address on purpose (only the comparison sees it).
namespace Loader {
namespace {

constexpr size_t MaxSites = 32;
static_assert(std::size(CleanLoadSites) <= MaxSites);

int                   g_mode  = 0;
bool                  g_count = false;
volatile bool         g_paused = false; // w244
uint64_t              g_calls[MaxSites] {}; // KYTY_CLEAN_LOADS_STATS=1: roughly (not atomic)
std::atomic<uint64_t> g_backing[MaxSites] {};
std::atomic<uint64_t> g_trap {0}, g_checked {0}, g_wrong {0};

void Report() {
	static std::atomic<int64_t> last {0};
	const auto now  = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
	auto       then = last.load(std::memory_order_relaxed);
	if (now - then < 10 || !last.compare_exchange_strong(then, now)) {
		return;
	}
	char   line[1400];
	size_t n     = 0;
	uint64_t all = 0;
	for (size_t i = 0; i < std::size(CleanLoadSites); i++) {
		const auto b = g_backing[i].load(std::memory_order_relaxed);
		all += b;
		n += static_cast<size_t>(std::snprintf(line + n, sizeof(line) - n, " %s=%llu/%llu", CleanLoadSites[i].name,
		                                       static_cast<unsigned long long>(b), static_cast<unsigned long long>(g_calls[i])));
	}
	std::fprintf(stderr, "[clean-loads] from backing=%llu left to trap=%llu checked=%llu wrong=%llu |%s\n",
	             static_cast<unsigned long long>(all), static_cast<unsigned long long>(g_trap.load()),
	             static_cast<unsigned long long>(g_checked.load()), static_cast<unsigned long long>(g_wrong.load()), line);
}

void ReadWords(void* to, uint64_t from, uint32_t size) {
	for (uint32_t i = 0; i < size / 4; i++) {
		static_cast<uint32_t*>(to)[i] = reinterpret_cast<const volatile uint32_t*>(from)[i];
	}
}

void Check(uint64_t address, const uint8_t* backing, uint32_t size) {
	const auto from = reinterpret_cast<uint64_t>(backing) + (g_mode == 3 ? 4 : 0);
	// The game or the GPU may change the bytes between the two reads: only a lasting difference counts.
	for (int turn = 0; turn < 4; turn++) {
		uint32_t a[4] {}, b[4] {}, c[4] {};
		ReadWords(a, from, size);
		ReadWords(b, address, size);
		ReadWords(c, from, size);
		if (std::memcmp(a, b, size) == 0 || std::memcmp(b, c, size) == 0) {
			g_checked.fetch_add(1, std::memory_order_relaxed);
			return;
		}
	}
	g_checked.fetch_add(1, std::memory_order_relaxed);
	if (const auto n = g_wrong.fetch_add(1); n < 8) {
		std::fprintf(stderr, "[clean-loads] WRONG at 0x%llx size %u\n", static_cast<unsigned long long>(address), size);
	}
}

// First of the two: no vector registers may change (the code behind the game saves none for it).
KYTY_SYSV_ABI __attribute__((target("general-regs-only"), noinline)) uint64_t Watched(uint64_t address, uint64_t what) {
	if (g_count) {
		g_calls[(what >> 8u) & (MaxSites - 1)]++;
	}
	using View        = Libs::Graphics::ReadWatchView;
	const auto* table = View::regions;
	const auto  last  = address + (what & 0xffu) - 1;
	if (table == nullptr || last >= View::Limit || g_paused) {
		return 0;
	}
	const auto* region = static_cast<const uint8_t*>(__atomic_load_n(table + (address >> View::RegionShift), __ATOMIC_ACQUIRE));
	if (region != nullptr &&
	    (region[View::PagesOffset + ((address & View::RegionMask) >> View::PageShift)] & View::ReadBit) != 0) {
		return 1;
	}
	if (((address ^ last) >> View::PageShift) != 0) { // the load crosses into the next page
		region = static_cast<const uint8_t*>(__atomic_load_n(table + (last >> View::RegionShift), __ATOMIC_ACQUIRE));
		return region != nullptr &&
		       (region[View::PagesOffset + ((last & View::RegionMask) >> View::PageShift)] & View::ReadBit) != 0;
	}
	return 0;
}

// Second, for a read-watched page: where the bytes can be read. The vector registers are saved.
KYTY_SYSV_ABI uint64_t Resolve(uint64_t address, uint64_t what) {
	const auto     size    = static_cast<uint32_t>(what & 0xffu);
	const uint8_t* backing = Libs::LibKernel::Memory::FindCleanWatchedBacking(address, size);
	if (backing == nullptr) {
		g_trap.fetch_add(1, std::memory_order_relaxed);
		return address;
	}
	const auto n = g_backing[(what >> 8u) & (MaxSites - 1)].fetch_add(1, std::memory_order_relaxed);
	if (g_mode >= 2) {
		Check(address, backing, size);
	}
	if ((n & 0x3ffu) == 0) {
		Report();
	}
	return reinterpret_cast<uint64_t>(backing);
}

} // namespace

void PauseCleanLoads(bool pause) noexcept {
	g_paused = pause;
}

void InstallCleanLoads(uint64_t base, uint64_t size) {
	const char* mode = KYTY_ENV("KYTY_CLEAN_LOADS");
	g_mode           = mode != nullptr ? std::atoi(mode) : 0;
	if (g_mode <= 0) {
		return;
	}
	g_count             = KYTY_ENV("KYTY_CLEAN_LOADS_STATS") != nullptr;
	const char* only    = KYTY_ENV("KYTY_CLEAN_LOADS_SITES"); // bit per site
	const auto  sites   = only != nullptr ? std::strtoull(only, nullptr, 0) : ~0ull;
	const auto  code_sz = sizeof(CleanLoadCode);
	if (CleanLoadCave + code_sz > size) {
		return;
	}
	// Another game, another version or a changed file: every byte must be the one the code was made for.
	auto* cave = reinterpret_cast<uint8_t*>(base + CleanLoadCave);
	for (size_t i = 0; i < std::size(CleanLoadSites); i++) {
		const auto& s = CleanLoadSites[i];
		if (std::memcmp(reinterpret_cast<const void*>(base + s.at), s.bytes, s.length) != 0) {
			std::fprintf(stderr, "[clean-loads] %s differs: nothing replaced\n", s.name);
			return;
		}
	}
	for (size_t i = 0; i < code_sz; i++) {
		if (cave[i] != 0) {
			std::fprintf(stderr, "[clean-loads] no room behind the code: nothing replaced\n");
			return;
		}
	}
	const auto write = [](uint64_t at, const void* bytes, size_t n) {
		const auto first = at & ~static_cast<uint64_t>(0x3fff);
		const auto span  = ((at + n + 0x3fff) & ~static_cast<uint64_t>(0x3fff)) - first;
		Libs::LibKernel::Memory::ProtectGuestMemory(first, span, Common::VirtualMemory::Mode::ExecuteReadWrite);
		std::memcpy(reinterpret_cast<void*>(at), bytes, n);
		Libs::LibKernel::Memory::ProtectGuestMemory(first, span, Common::VirtualMemory::Mode::Execute);
		Common::VirtualMemory::FlushInstructionCache(at, n);
	};
	uint8_t code[sizeof(CleanLoadCode)];
	std::memcpy(code, CleanLoadCode, code_sz);
	const uint64_t slots[2] = {reinterpret_cast<uint64_t>(&Watched), reinterpret_cast<uint64_t>(&Resolve)};
	std::memcpy(code, slots, sizeof(slots));
	write(base + CleanLoadCave, code, code_sz);
	int done = 0;
	for (size_t i = 0; i < std::size(CleanLoadSites); i++) {
		if (((sites >> i) & 1u) == 0) {
			continue;
		}
		const auto& s = CleanLoadSites[i];
		uint8_t     jump[16];
		std::memset(jump, 0x90, sizeof(jump));
		jump[0]          = 0xe9;
		const auto delta = static_cast<int32_t>(static_cast<int64_t>(s.stub) - static_cast<int64_t>(s.at + 5));
		std::memcpy(jump + 1, &delta, 4);
		write(base + s.at, jump, s.length);
		done++;
	}
	std::fprintf(stderr, "[clean-loads] mode %d, %d places replaced\n", g_mode, done);
}

} // namespace Loader
