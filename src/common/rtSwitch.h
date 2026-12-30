#ifndef EMULATOR_SRC_COMMON_RTSWITCH_H_
#define EMULATOR_SRC_COMMON_RTSWITCH_H_

#include "common/cachedGetenv.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>

// w166 (Mac, 12-24): ray-traced reflections on or off at any moment (F9), off at every start unless
// KYTY_RT_START=1. Off: the four ray-tracing shaders and the two passes that filter their result are skipped
// (with the ray tracing alone skipped, the history pass spread old data: blocks in the glass).
namespace Common::RtSwitch {

// Ray tracing is there at all (the launcher names its shaders).
inline bool Available() {
	static const bool available = [] {
		const char* value = KYTY_ENV("KYTY_RT_CALLABLES");
		return value != nullptr && value[0] != '\0' && value[1] != '\0';
	}();
	return available;
}

// w260 KYTY_RT_NEVER=1: no ray tracing for the whole session, and nothing done for it: the four shaders that keep the
// reflections' scene (its boxes) up to date are left out (-1.2 ms a frame in the big fight), and no further ray-tracing programs are
// built. F9 cannot turn it on: that scene would be missing everything built meanwhile, and rays through stale boxes can hang the GPU.
inline bool Never() {
	static const bool never = [] {
		const char* value = KYTY_ENV("KYTY_RT_NEVER");
		return value != nullptr && value[0] == '1';
	}();
	return never;
}

inline std::atomic<bool>& State() {
	static std::atomic<bool> on {[] {
		if (Never()) return false;
		const char* value = KYTY_ENV("KYTY_RT_START");
		return value != nullptr && value[0] == '1';
	}()};
	return on;
}

inline bool On() { return State().load(std::memory_order_relaxed); }

inline bool Toggle() {
	if (Never()) {
		std::fprintf(stderr, "[rt-switch] ray tracing stays off in this session (KYTY_RT_NEVER)\n");
		return false;
	}
	const bool on = !On();
	State().store(on, std::memory_order_relaxed);
	std::fprintf(stderr, "[rt-switch] ray tracing %s (F9)\n", on ? "on" : "off");
	return on;
}

// w167 (Mac, 12-24: Logan without his suit in a window): rays go through a material whose shader is not built yet.
// While the pipeline that runs lacks more than a tenth of the materials the game calls, the reflections stay hidden:
// that shader's rays and the two filters are skipped. The builds go on. KYTY_RT_HIDE_UNFINISHED=0: shown as before.
inline std::atomic<int64_t> g_unfinished_ms {0};      // when a shader was last seen unfinished

inline int64_t NowMs() {
	return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Called at each dispatch of a ray-tracing shader: whether to leave it out.
inline bool Unfinished(uint64_t shader_hash, bool ready, size_t have, size_t known) {
	static const bool hide = [] {
		const char* value = KYTY_ENV("KYTY_RT_HIDE_UNFINISHED");
		return value == nullptr || value[0] != '0';
	}();
	// w172: once a shader's reflections have been shown they stay, unless half its materials are missing (in a
	// fight the game brings new ones all the time: 147 of 172 kept the glass hidden for minutes).
	struct Entry { std::atomic<uint64_t> hash {0}; std::atomic<bool> shown {false}, told {false}; std::atomic<int64_t> since {0}, last {0}; };
	static std::array<Entry, 8> entries;
	Entry* entry = &entries.back();
	for (auto& e: entries) {
		uint64_t none = 0;
		if (e.hash.load(std::memory_order_relaxed) == shader_hash || e.hash.compare_exchange_strong(none, shader_hash) || none == shader_hash) {
			entry = &e;
			break;
		}
	}
	const bool shown = entry->shown.load(std::memory_order_relaxed);
	if (!hide || (ready && (shown ? have * 2u >= known : have * 10u >= known * 9u))) {
		entry->shown.store(true, std::memory_order_relaxed);
		// w191: how long they were gone (two variants of a shader alternate: back = none hidden for a second).
		if (entry->told.load(std::memory_order_relaxed) && NowMs() - entry->last.load(std::memory_order_relaxed) > 1000) {
			entry->told.store(false, std::memory_order_relaxed);
			std::fprintf(stderr, "[rt-switch] reflections of %016llx back after %.1f s\n", static_cast<unsigned long long>(shader_hash),
			             static_cast<double>(entry->last.load(std::memory_order_relaxed) - entry->since.load(std::memory_order_relaxed)) / 1000.0);
		}
		return false;
	}
	g_unfinished_ms.store(NowMs(), std::memory_order_relaxed);
	entry->last.store(NowMs(), std::memory_order_relaxed);
	if (!entry->told.exchange(true, std::memory_order_relaxed)) {
		entry->since.store(NowMs(), std::memory_order_relaxed);
		std::fprintf(stderr, "[rt-switch] reflections hidden while %016llx builds: %zu of %zu materials%s\n",
		             static_cast<unsigned long long>(shader_hash), have, known, ready ? "" : ", pipeline not ready");
	}
	return true;
}

// w172 (Mac, 12-24: white blocks on people, ray tracing on or off): a skipped shader left its output images as they
// were, memory the game uses for other things in the same frame, and the filters and the lighting read it. Now the
// ray-tracing shaders are never left out before their bindings are known: their output images are cleared once a
// frame before the first of them, those that are off or unfinished do not trace, and the filters always run.
// KYTY_RT_BLANK=0: as before.
inline bool Blanks() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_RT_BLANK");
		return Available() && (value == nullptr || value[0] != '0');
	}();
	return on;
}
inline bool AnyMissing() { return !On() || NowMs() - g_unfinished_ms.load(std::memory_order_relaxed) < 1000; }

inline bool Skips(uint64_t shader_hash) {
	static constexpr std::array<uint64_t, 6> hashes {0xe6d76d24f59f8015ull, 0x384f47083f0d5e08ull, 0xfc0537b7278db60cull,
	                                                 0x29be8047c4e86afeull, 0x2feed4c0d841a3c4ull, 0x3ee4f338999f49d6ull};
	if (!Available() || Blanks()) {
		return false;
	}
	if (On()) {
		return (shader_hash == hashes[4] || shader_hash == hashes[5]) &&
		       NowMs() - g_unfinished_ms.load(std::memory_order_relaxed) < 250;
	}
	for (const auto hash: hashes) {
		if (hash == shader_hash) return true;
	}
	return false;
}

} // namespace Common::RtSwitch

#endif
