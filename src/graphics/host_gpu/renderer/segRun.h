#ifndef KYTY_GRAPHICS_SEG_RUN_H_
#define KYTY_GRAPHICS_SEG_RUN_H_

// w09 (12-12) KYTY_SEG_RUN=1: how much of the command thread's packet time sits in runs of
// consecutive draws/dispatches that a worker could record (no render-pass break, no draw that writes
// memory, no packet other than register writes between them). [seg-run] every 10 s, per thread:
// packet time by the length of the run it falls in, and what ended the runs.

#include "common/cachedGetenv.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <intrin.h>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics::SegRun {

inline bool Enabled() {
	static const bool on = KYTY_ENV("KYTY_SEG_RUN") != nullptr;
	return on;
}

inline thread_local uint64_t t_render_ends = 0;     // CommandBuffer::EndRendering (a pass really ended)
inline thread_local bool     t_item_writes = false; // ExecutePreparedDraw: the draw writes memory

enum Cut : uint32_t { CutNop = 256, CutRender = 320, CutWrites = 321, CutSlice = 322, CutCount = 323 };

struct State {
	uint64_t run_items = 0, run_ticks = 0, total_ticks = 0, items = 0, runs = 0;
	std::array<uint64_t, 7>        bucket_ticks {};
	std::array<uint64_t, CutCount> cuts {};
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};

inline State& Get() {
	static thread_local State s;
	return s;
}

inline uint32_t Bucket(uint64_t items) {
	return items == 0 ? 0u : items == 1 ? 1u : items < 4 ? 2u : items < 8 ? 3u : items < 16 ? 4u : items < 64 ? 5u : 6u;
}

inline void Report(State& s) {
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last < std::chrono::seconds(10)) {
		return;
	}
	const double secs = std::chrono::duration<double>(now - s.last).count();
	s.last            = now;
	const double tot  = s.total_ticks == 0 ? 1.0 : static_cast<double>(s.total_ticks);
	std::vector<std::pair<uint64_t, uint32_t>> top;
	for (uint32_t i = 0; i < CutCount; i++) {
		if (s.cuts[i] != 0) top.emplace_back(s.cuts[i], i);
	}
	std::sort(top.rbegin(), top.rend());
	std::string cuts;
	char        buf[64];
	for (size_t i = 0; i < top.size() && i < 10; i++) {
		const auto r = top[i].second;
		if (r == CutRender) std::snprintf(buf, sizeof(buf), " pass=%.0f", static_cast<double>(top[i].first) / secs);
		else if (r == CutWrites) std::snprintf(buf, sizeof(buf), " writes=%.0f", static_cast<double>(top[i].first) / secs);
		else if (r == CutSlice) std::snprintf(buf, sizeof(buf), " slice=%.0f", static_cast<double>(top[i].first) / secs);
		else if (r >= CutNop) std::snprintf(buf, sizeof(buf), " nopR%02x=%.0f", r - CutNop, static_cast<double>(top[i].first) / secs);
		else std::snprintf(buf, sizeof(buf), " op%02x=%.0f", r, static_cast<double>(top[i].first) / secs);
		cuts += buf;
	}
	std::fprintf(stderr,
	             "[seg-run] %.0f s: items %.0f/s, runs %.0f/s | packet time in runs of 0 (non-items) %.1f %%, 1: %.1f %%, "
	             "2-3: %.1f %%, 4-7: %.1f %%, 8-15: %.1f %%, 16-63: %.1f %%, 64+: %.1f %% | cuts/s:%s\n",
	             secs, static_cast<double>(s.items) / secs, static_cast<double>(s.runs) / secs,
	             100.0 * static_cast<double>(s.bucket_ticks[0]) / tot, 100.0 * static_cast<double>(s.bucket_ticks[1]) / tot,
	             100.0 * static_cast<double>(s.bucket_ticks[2]) / tot, 100.0 * static_cast<double>(s.bucket_ticks[3]) / tot,
	             100.0 * static_cast<double>(s.bucket_ticks[4]) / tot, 100.0 * static_cast<double>(s.bucket_ticks[5]) / tot,
	             100.0 * static_cast<double>(s.bucket_ticks[6]) / tot, cuts.c_str());
	const auto last = s.last;
	s               = State {};
	s.last          = last;
}

inline void CutRun(State& s, uint32_t reason) {
	if (s.run_items != 0 || s.run_ticks != 0) {
		s.bucket_ticks[Bucket(s.run_items)] += s.run_ticks;
		s.runs += s.run_items != 0 ? 1u : 0u;
	}
	s.run_items = 0;
	s.run_ticks = 0;
	s.cuts[reason]++;
}

// One packet: register-only packets join the run, items extend it, anything else cuts it.
inline void Note(uint32_t opcode, bool register_only, bool item, uint64_t ticks, bool render_ended, bool writes) {
	auto& s = Get();
	s.total_ticks += ticks;
	if (register_only) {
		s.run_ticks += ticks;
	} else if (item) {
		s.items++;
		if (render_ended) {
			CutRun(s, CutRender); // this item starts a new pass: a new run
		}
		if (writes) {
			CutRun(s, CutWrites);
			s.bucket_ticks[0] += ticks;
		} else {
			s.run_items++;
			s.run_ticks += ticks;
		}
	} else {
		s.bucket_ticks[0] += ticks;
		CutRun(s, (opcode & 0xffu) == 0x10u ? CutNop + ((opcode >> 8u) & 0x3fu) : (opcode & 0xffu));
	}
	Report(s);
}

inline void NoteSliceEnd() {
	CutRun(Get(), CutSlice);
}

} // namespace Libs::Graphics::SegRun

#endif // KYTY_GRAPHICS_SEG_RUN_H_
