#ifndef EMULATOR_SRC_GRAPHICS_GUEST_GPU_CPUCENSUS_H_
#define EMULATOR_SRC_GRAPHICS_GUEST_GPU_CPUCENSUS_H_

// v523 (reviewers 11-30: "account for 100 % of the owner thread with coarse, low-overhead readings, by
// guest queue and command type"; KYTY_CPU_CENSUS=1, off by default). On each thread that runs the PM4
// loop, the time from one packet's start to the next packet's start is booked to the first packet's
// (queue, opcode); a gap longer than 200 us is booked as "waiting" instead (the loop ran dry or blocked).
// One rdtsc per packet, no nested timers. [cpu-census] every 10 s: ms per guest frame by queue and opcode
// (top entries), packets per frame, and the share of the thread's wall time each holds.

#include "common/frameSkips.h"
#include "common/cachedGetenv.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace Libs::Graphics::CpuCensus {

inline bool Enabled() {
	static const bool on = [] {
		const char* v = KYTY_ENV("KYTY_CPU_CENSUS");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

namespace Detail {
inline uint64_t Tsc() {
	return __rdtsc();
}
inline constexpr int Queues = 4; // 0 graphics, 1-3: compute queues (others fold into 3)
struct State {
	std::array<std::array<uint64_t, 256>, Queues> ticks {};
	std::array<std::array<uint64_t, 256>, Queues> count {};
	uint64_t wait_ticks = 0, waits = 0;
	uint64_t last_tsc = 0;
	int      last_q = -1, last_op = 0;
	uint64_t start_tsc = 0, start_flips = 0;
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
inline State& S() {
	static thread_local State s;
	return s;
}
} // namespace Detail

// The PM4 loop is about to run packet `opcode` of guest queue `queue`.
inline void NotePacket(uint32_t queue, uint32_t opcode) {
	if (!Enabled()) return;
	auto&          s   = Detail::S();
	const uint64_t now = Detail::Tsc();
	if (s.start_tsc == 0) {
		s.start_tsc   = now;
		s.start_flips = Common::FrameSkips::g_guest_flips.load(std::memory_order_relaxed);
		s.start       = std::chrono::steady_clock::now();
	}
	if (s.last_q >= 0) {
		const uint64_t d = now - s.last_tsc;
		// ~200 us at 2-5 GHz TSC: calibrated at the report; 600k ticks is ~200 us at 3 GHz.
		if (d > 600000) {
			s.wait_ticks += d;
			s.waits++;
		} else {
			s.ticks[s.last_q][s.last_op] += d;
			s.count[s.last_q][s.last_op]++;
		}
	}
	s.last_q   = static_cast<int>(std::min<uint32_t>(queue, Detail::Queues - 1));
	s.last_op  = static_cast<int>(opcode & 0xffu);
	s.last_tsc = now;
	const auto t = std::chrono::steady_clock::now();
	if (t - s.start < std::chrono::seconds(10)) return;
	const double secs   = std::chrono::duration<double>(t - s.start).count();
	const double tsc_hz = static_cast<double>(now - s.start_tsc) / std::max(secs, 0.001);
	const double frames = static_cast<double>(std::max<uint64_t>(
	    Common::FrameSkips::g_guest_flips.load(std::memory_order_relaxed) - s.start_flips, 1));
	const auto   ms_f   = [&](uint64_t ticks) { return static_cast<double>(ticks) / tsc_hz * 1e3 / frames; };
	struct Row {
		int      q, op;
		uint64_t ticks, count;
	};
	std::vector<Row> rows;
	uint64_t         total = 0, packets = 0;
	for (int q = 0; q < Detail::Queues; q++) {
		for (int op = 0; op < 256; op++) {
			if (s.count[q][op] == 0) continue;
			rows.push_back({q, op, s.ticks[q][op], s.count[q][op]});
			total += s.ticks[q][op];
			packets += s.count[q][op];
		}
	}
	std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.ticks > b.ticks; });
	char head[320];
	std::snprintf(head, sizeof(head),
	              "[cpu-census] %.1f s, %.0f frames (%.1f fps): in packets %.2f ms/frame (%.0f packets/frame), waiting "
	              "%.2f ms/frame (%.0f gaps/frame), wall %.2f ms/frame | top (queue:opcode ms/frame count/frame):",
	              secs, frames, frames / secs, ms_f(total), static_cast<double>(packets) / frames, ms_f(s.wait_ticks),
	              static_cast<double>(s.waits) / frames, secs * 1e3 / frames);
	std::string line = head;
	for (size_t i = 0; i < rows.size() && i < 18; i++) {
		char item[64];
		std::snprintf(item, sizeof(item), " %d:%02x %.2f/%.0f", rows[i].q, rows[i].op, ms_f(rows[i].ticks),
		              static_cast<double>(rows[i].count) / frames);
		line += item;
	}
	std::fprintf(stderr, "%s\n", line.c_str());
	s.ticks      = {};
	s.count      = {};
	s.wait_ticks = s.waits = 0;
	s.start_tsc            = now;
	s.start_flips          = Common::FrameSkips::g_guest_flips.load(std::memory_order_relaxed);
	s.start                = t;
}

} // namespace Libs::Graphics::CpuCensus

#endif /* EMULATOR_SRC_GRAPHICS_GUEST_GPU_CPUCENSUS_H_ */
