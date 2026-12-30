#ifndef EMULATOR_SRC_COMMON_DRAWLEDGER_H_
#define EMULATOR_SRC_COMMON_DRAWLEDGER_H_

#include "common/cachedGetenv.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// w197 (Mac 12-25: Sabretooth, Mystique and Omega Red without hair after an hour, never seen again): what was drawn
// and what was left out, always on. One counter record per shader pair, no text while playing. F10 (or the file
// _draw_reports/now, or every 5 minutes) writes _draw_reports/draws_<n>_<why>.txt. A report with the hair missing
// against one with the hair says: the draw is not there (the game never sent it), left out (and why), sent with other
// counts, or drawn all the same. KYTY_DRAW_LEDGER=0: off.
namespace Common::DrawLedger {

enum Kind : uint32_t { Drawn, NoPipeline, NotPrepared, KindCount };

struct Entry {
	uint64_t vs = 0, ps = 0;
	bool     used = false;
	uint64_t first_flip = 0;
	std::array<uint64_t, KindCount> total {}, last_flip {};
	uint32_t recent = 0, recent_flip_base = 0; // drawn since the last report
	uint32_t count = 0, instances = 0;         // of the last one
	uint64_t args_address = 0;                 // counts the GPU reads (0: none)
};

inline bool On() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_DRAW_LEDGER");
		return value == nullptr || value[0] != '0';
	}();
	return on;
}

constexpr uint32_t Slots = 1u << 14;
struct Data {
	std::mutex                                                  mutex;
	std::vector<Entry>                                          table = std::vector<Entry>(Slots);
	uint32_t                                                    pairs = 0, lost_pairs = 0;
	std::map<std::pair<uint64_t, std::string>, std::array<uint64_t, 3>> skips; // (shader, why) -> count, first, last flip
};
inline Data& Get() {
	static Data data;
	return data;
}
inline std::atomic<uint64_t> g_flip {0};
inline std::atomic<bool>     g_asked {false};

inline void Note(Kind kind, uint64_t vs, uint64_t ps, uint32_t count, uint32_t instances, uint64_t args_address) {
	if (!On()) return;
	auto&           data = Get();
	std::lock_guard lock(data.mutex);
	uint32_t        at = static_cast<uint32_t>((vs ^ (ps * 0x9e3779b97f4a7c15ull)) >> 7u) & (Slots - 1u);
	for (uint32_t i = 0; i < 32; i++, at = (at + 1u) & (Slots - 1u)) {
		auto& e = data.table[at];
		if (!e.used) {
			e.used = true; e.vs = vs; e.ps = ps; e.first_flip = g_flip.load(std::memory_order_relaxed);
			data.pairs++;
		} else if (e.vs != vs || e.ps != ps) {
			continue;
		}
		e.total[kind]++;
		e.last_flip[kind] = g_flip.load(std::memory_order_relaxed);
		if (kind == Drawn) e.recent++;
		e.count = count; e.instances = instances; e.args_address = args_address;
		return;
	}
	data.lost_pairs++;
}

// A shader the pipeline cache refused (gave up, resources, still compiling).
inline void Skip(const char* why, const char* stage, uint64_t hash, int line) {
	if (!On()) return;
	auto&           data = Get();
	const auto      flip = g_flip.load(std::memory_order_relaxed);
	std::lock_guard lock(data.mutex);
	if (data.skips.size() > 4096) return;
	auto& s = data.skips[{hash, std::string(why) + " " + stage + " " + std::to_string(line)}];
	if (s[0]++ == 0) s[1] = flip;
	s[2] = flip;
}

inline void Write(const char* why) {
	auto&              data = Get();
	std::vector<Entry> entries;
	decltype(Data::skips) skips;
	uint32_t           lost = 0;
	{
		std::lock_guard lock(data.mutex);
		for (auto& e: data.table) {
			if (!e.used) continue;
			entries.push_back(e);
			e.recent = 0;
		}
		skips = data.skips;
		lost  = data.lost_pairs;
	}
	const auto flip = g_flip.load(std::memory_order_relaxed);
	static std::atomic<uint32_t> number {0};
	const auto n = number.fetch_add(1);
	std::thread([entries = std::move(entries), skips = std::move(skips), lost, flip, n, reason = std::string(why)]() mutable {
		std::error_code ec;
		std::filesystem::create_directories("_draw_reports", ec);
		const auto session = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
		static const auto started = session;
		char       path[160];
		std::snprintf(path, sizeof(path), "_draw_reports/draws_%lld_%03u_%s.txt", static_cast<long long>(started), n, reason.c_str());
		FILE* f = std::fopen(path, "w");
		if (f == nullptr) return;
		std::fprintf(f, "# frame %llu, %zu shader pairs, %u not kept | now = in the last 120 frames\n", static_cast<unsigned long long>(flip), entries.size(), lost);
		std::fprintf(f, "# vs ps | now drawn nopipe notready | total drawn nopipe notready | first last | count x instances args\n");
		std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.vs != b.vs ? a.vs < b.vs : a.ps < b.ps; });
		for (const auto& e: entries) {
			const auto now = [&](Kind k) { return e.total[k] != 0 && e.last_flip[k] + 120 >= flip ? 1 : 0; };
			std::fprintf(f, "%016llx %016llx | %d %d %d | %llu %llu %llu | %llu %llu | %u x %u %llx\n", static_cast<unsigned long long>(e.vs),
			             static_cast<unsigned long long>(e.ps), now(Drawn), now(NoPipeline), now(NotPrepared),
			             static_cast<unsigned long long>(e.total[0]), static_cast<unsigned long long>(e.total[1]),
			             static_cast<unsigned long long>(e.total[2]), static_cast<unsigned long long>(e.first_flip),
			             static_cast<unsigned long long>(std::max({e.last_flip[0], e.last_flip[1], e.last_flip[2]})), e.count, e.instances,
			             static_cast<unsigned long long>(e.args_address));
		}
		std::fprintf(f, "# shaders left out: hash why stage line | now | times first last\n");
		for (const auto& [key, s]: skips) {
			std::fprintf(f, "skip %016llx %s | %d | %llu %llu %llu\n", static_cast<unsigned long long>(key.first), key.second.c_str(),
			             s[2] + 120 >= flip ? 1 : 0, static_cast<unsigned long long>(s[0]), static_cast<unsigned long long>(s[1]),
			             static_cast<unsigned long long>(s[2]));
		}
		std::fclose(f);
		std::fprintf(stderr, "[draw-report] %s\n", path);
	}).detach();
}

inline void Ask() { g_asked.store(true, std::memory_order_relaxed); }

// GPU thread, at each guest flip.
inline void Flip() {
	if (!On()) return;
	const auto  flip = g_flip.fetch_add(1, std::memory_order_relaxed) + 1;
	static auto last = std::chrono::steady_clock::now();
	if (g_asked.exchange(false, std::memory_order_relaxed)) {
		Write("f10");
	} else if (flip % 64 == 0) {
		std::error_code ec;
		const auto      now = std::chrono::steady_clock::now();
		if (std::filesystem::remove("_draw_reports/now", ec)) {
			Write("asked");
		} else if (now - last >= std::chrono::minutes(5)) {
			last = now;
			Write("auto");
		}
	}
}

} // namespace Common::DrawLedger

#endif // EMULATOR_SRC_COMMON_DRAWLEDGER_H_
