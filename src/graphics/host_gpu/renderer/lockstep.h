#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LOCKSTEP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LOCKSTEP_H_

// v469 diagnostics (KYTY_LOCKSTEP=1, addendum 7 L): the walk's group of small compute shaders that
// run in lockstep (~220 times a frame each). Every dispatch is noted on the GPU thread (both
// RenderExecutor::DispatchDirectRecord and DispatchIndirectRecord, where the dispatch delta is
// captured), and every GPU write (BufferCache::NoteGpuWriteTick, by the shader whose bindings were
// prepared). Per 5 s, as [lockstep]:
// L1 the dispatch sequence between two dispatches of the anchor shader (the first of
//    KYTY_LOCKSTEP_SHADERS; default bad108e74fb72e9f): the most common sequences, iterations per
//    frame, and iterations per guest submission (p50 / max);
// L2 per group shader, its dispatch against its previous one: what differs (user SGPRs, group
//    counts, direct/indirect, buffer slots' guest address or size, shader data words), as shares;
// L3 per group shader: whether its buffer slots overlap a range the dispatch just before it wrote
//    (a dependency), and whether it is recorded in the same command buffer as that dispatch.
// Off: one load of a static bool per dispatch and per noted write.

#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "common/cachedGetenv.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::Lockstep {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_LOCKSTEP");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

namespace Detail {

inline const std::vector<uint64_t>& Group() {
	static const std::vector<uint64_t> group = [] {
		std::vector<uint64_t> out;
		const char*           value = KYTY_ENV("KYTY_LOCKSTEP_SHADERS");
		std::string           text  = value != nullptr && value[0] != '\0'
		                                  ? value
		                                  : "bad108e74fb72e9f,c4df2a00067e0666,4e7f2c6bb9b158a1,8bfd230b9cd875a2";
		size_t                pos   = 0;
		while (pos < text.size()) {
			const size_t comma = text.find(',', pos);
			const auto   item  = text.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
			if (!item.empty()) out.push_back(std::strtoull(item.c_str(), nullptr, 16));
			if (comma == std::string::npos) break;
			pos = comma + 1;
		}
		return out;
	}();
	return group;
}
inline int GroupIndex(uint64_t hash) {
	const auto& g = Group();
	for (size_t i = 0; i < g.size(); i++) {
		if (g[i] == hash) return static_cast<int>(i);
	}
	return -1;
}

struct Range {
	uint64_t begin = 0, end = 0;
};
struct Prev {
	bool                  valid = false, indirect = false;
	uint32_t              groups[3] {};
	std::vector<uint32_t> sgpr;
	std::vector<Range>    slots;
	std::vector<uint32_t> data;
};
// L2 classes, as bits: 1 user SGPRs, 2 group counts, 4 direct/indirect, 8 slot address, 16 slot
// size or slot count, 32 shader data.
struct ShaderStat {
	uint64_t                     n = 0, first = 0;
	std::map<uint32_t, uint64_t> diff; // bit mask -> dispatches
	uint64_t sgpr_words = 0, data_words = 0, slots_changed = 0, slots = 0;
	uint64_t dep = 0, same_cb = 0, prev_group = 0; // L3
};
struct State {
	std::mutex                             mutex;
	std::vector<Prev>                      prev;
	std::vector<ShaderStat>                stat;
	std::vector<Range>                     writes_now;  // writes since the last noted dispatch
	std::vector<Range>                     writes_prev; // the previous dispatch's writes
	uint64_t                               prev_hash = 0, prev_serial = 0;
	std::vector<uint64_t>                  seq;         // dispatches since the last anchor
	std::unordered_map<std::string, uint64_t> seqs;
	uint64_t                               anchors = 0, cur_submit = ~0ull, iters_in_submit = 0;
	std::vector<uint64_t>                  per_submit;
	uint64_t                               frames_base = 0;
	std::chrono::steady_clock::time_point  last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static State s;
	return s;
}

inline bool Overlaps(const std::vector<Range>& a, const std::vector<Range>& b) {
	for (const auto& x: a) {
		for (const auto& y: b) {
			if (x.begin < y.end && y.begin < x.end) return true;
		}
	}
	return false;
}

inline void Report(State& s) {
	const uint64_t frames = GpuTiming::Detail::g_frames.load(std::memory_order_relaxed);
	const double   f      = static_cast<double>(frames > s.frames_base ? frames - s.frames_base : 1);
	s.frames_base         = frames;
	if (s.iters_in_submit != 0) {
		s.per_submit.push_back(s.iters_in_submit);
		s.iters_in_submit = 0;
	}
	std::sort(s.per_submit.begin(), s.per_submit.end());
	const auto pct = [&](double q) {
		return s.per_submit.empty() ? 0ull
		                            : static_cast<unsigned long long>(
		                                  s.per_submit[std::min(s.per_submit.size() - 1,
		                                                        static_cast<size_t>(q * static_cast<double>(s.per_submit.size())))]);
	};
	std::fprintf(stderr,
	             "[lockstep] 5 s, %.0f frames: anchor %016llx %.1f iterations/f, in %zu submissions "
	             "(iterations per submission p50 %llu p90 %llu max %llu)\n",
	             f, (unsigned long long)Group()[0], static_cast<double>(s.anchors) / f, s.per_submit.size(), pct(0.5),
	             pct(0.9), s.per_submit.empty() ? 0ull : (unsigned long long)s.per_submit.back());
	std::vector<std::pair<std::string, uint64_t>> seqs(s.seqs.begin(), s.seqs.end());
	std::sort(seqs.begin(), seqs.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
	for (size_t i = 0; i < seqs.size() && i < 5; i++) {
		std::fprintf(stderr, "[lockstep]   L1 sequence %5.1f%% (%.1f/f): %s\n",
		             s.anchors != 0 ? 100.0 * static_cast<double>(seqs[i].second) / static_cast<double>(s.anchors) : 0.0,
		             static_cast<double>(seqs[i].second) / f, seqs[i].first.c_str());
	}
	static const char* bit_names[6] = {"sgpr", "groups", "kind", "slot-addr", "slot-size", "data"};
	for (size_t i = 0; i < s.stat.size(); i++) {
		auto& st = s.stat[i];
		if (st.n == 0) continue;
		std::string diff;
		std::vector<std::pair<uint32_t, uint64_t>> d(st.diff.begin(), st.diff.end());
		std::sort(d.begin(), d.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
		for (size_t k = 0; k < d.size() && k < 6; k++) {
			std::string name;
			for (int b = 0; b < 6; b++) {
				if ((d[k].first & (1u << b)) != 0) name += std::string(name.empty() ? "" : "+") + bit_names[b];
			}
			if (name.empty()) name = "identical";
			char text[96];
			std::snprintf(text, sizeof(text), " %s %.1f%%;", name.c_str(),
			              100.0 * static_cast<double>(d[k].second) / static_cast<double>(st.n - st.first));
			diff += text;
		}
		const double cmp = static_cast<double>(st.n - st.first);
		std::fprintf(stderr,
		             "[lockstep]   L2 %016llx %.1f/f vs its previous dispatch:%s | per dispatch: sgpr words "
		             "changed %.2f, data words changed %.2f, slots changed %.2f of %.2f\n",
		             (unsigned long long)Group()[i], static_cast<double>(st.n) / f, diff.c_str(),
		             cmp > 0 ? static_cast<double>(st.sgpr_words) / cmp : 0.0,
		             cmp > 0 ? static_cast<double>(st.data_words) / cmp : 0.0,
		             cmp > 0 ? static_cast<double>(st.slots_changed) / cmp : 0.0,
		             st.n > 0 ? static_cast<double>(st.slots) / static_cast<double>(st.n) : 0.0);
		std::fprintf(stderr,
		             "[lockstep]   L3 %016llx: binds a range the dispatch before it wrote %.1f%%, same command "
		             "buffer as that dispatch %.1f%%, that dispatch is a group shader %.1f%%\n",
		             (unsigned long long)Group()[i], 100.0 * static_cast<double>(st.dep) / static_cast<double>(st.n),
		             100.0 * static_cast<double>(st.same_cb) / static_cast<double>(st.n),
		             100.0 * static_cast<double>(st.prev_group) / static_cast<double>(st.n));
		st = {};
	}
	s.seqs.clear();
	s.per_submit.clear();
	s.anchors = 0;
}

} // namespace Detail

// BufferCache::NoteGpuWriteTick: a GPU write of [begin, end).
inline void NoteWrite(uint64_t begin, uint64_t end) {
	if (!Enabled() || end <= begin) return;
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	if (s.writes_now.size() < 256u) s.writes_now.push_back({begin, end});
}

// A dispatch recorded on the GPU thread. `slots`: the bindings' guest ranges (address, size).
template <typename Sources>
inline void NoteDispatch(uint64_t hash, uint64_t submit_id, bool indirect, uint32_t gx, uint32_t gy, uint32_t gz,
                         const uint32_t* sgpr, uint32_t sgpr_count, const Sources& slots,
                         const std::vector<uint32_t>& data, uint64_t command_serial) {
	if (!Enabled()) return;
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	const auto&     group = Detail::Group();
	if (s.prev.size() != group.size()) {
		s.prev.resize(group.size());
		s.stat.resize(group.size());
	}
	// L1
	const int gi = Detail::GroupIndex(hash);
	if (gi == 0) {
		if (s.anchors != 0 || !s.seq.empty()) {
			std::string key;
			for (const auto h: s.seq) {
				char text[24];
				const int gj = Detail::GroupIndex(h);
				if (gj >= 0) {
					std::snprintf(text, sizeof(text), "G%d ", gj);
				} else {
					std::snprintf(text, sizeof(text), "%06llx ", (unsigned long long)(h >> 40u));
				}
				key += text;
				if (key.size() > 300) {
					key += "...";
					break;
				}
			}
			s.seqs[key]++;
		}
		s.seq.clear();
		s.anchors++;
		if (submit_id != s.cur_submit) {
			if (s.iters_in_submit != 0) s.per_submit.push_back(s.iters_in_submit);
			s.iters_in_submit = 0;
			s.cur_submit      = submit_id;
		}
		s.iters_in_submit++;
	}
	if (s.seq.size() < 64u) s.seq.push_back(hash);
	// L2, L3
	std::vector<Detail::Range> ranges;
	ranges.reserve(slots.size());
	for (const auto& r: slots) ranges.push_back({r.address, r.address + r.size});
	if (gi >= 0) {
		auto& st = s.stat[static_cast<size_t>(gi)];
		auto& p  = s.prev[static_cast<size_t>(gi)];
		st.n++;
		st.slots += ranges.size();
		if (!p.valid) {
			st.first++;
		} else {
			uint32_t mask = 0;
			uint64_t sw = 0, dw = 0, slc = 0;
			const uint32_t n_sgpr = std::min<uint32_t>(sgpr_count, 32u);
			if (p.sgpr.size() != n_sgpr) {
				mask |= 1u;
				sw += n_sgpr;
			} else {
				for (uint32_t k = 0; k < n_sgpr; k++) sw += p.sgpr[k] != sgpr[k] ? 1u : 0u;
				if (sw != 0) mask |= 1u;
			}
			if (p.groups[0] != gx || p.groups[1] != gy || p.groups[2] != gz) mask |= 2u;
			if (p.indirect != indirect) mask |= 4u;
			if (p.slots.size() != ranges.size()) {
				mask |= 16u;
				slc += ranges.size();
			} else {
				for (size_t k = 0; k < ranges.size(); k++) {
					const bool addr = p.slots[k].begin != ranges[k].begin;
					const bool size = (p.slots[k].end - p.slots[k].begin) != (ranges[k].end - ranges[k].begin);
					if (addr) mask |= 8u;
					if (size) mask |= 16u;
					slc += addr || size ? 1u : 0u;
				}
			}
			if (p.data.size() != data.size()) {
				mask |= 32u;
				dw += data.size();
			} else {
				for (size_t k = 0; k < data.size(); k++) dw += p.data[k] != data[k] ? 1u : 0u;
				if (dw != 0) mask |= 32u;
			}
			st.diff[mask]++;
			st.sgpr_words += sw;
			st.data_words += dw;
			st.slots_changed += slc;
		}
		p.valid     = true;
		p.indirect  = indirect;
		p.groups[0] = gx;
		p.groups[1] = gy;
		p.groups[2] = gz;
		p.sgpr.assign(sgpr, sgpr + std::min<uint32_t>(sgpr_count, 32u));
		p.slots = ranges;
		p.data  = data;
		if (Detail::Overlaps(ranges, s.writes_prev)) st.dep++;
		if (command_serial == s.prev_serial) st.same_cb++;
		if (Detail::GroupIndex(s.prev_hash) >= 0) st.prev_group++;
	}
	// This dispatch's own writes were noted while its bindings were prepared (before this call).
	s.writes_prev.swap(s.writes_now);
	s.writes_now.clear();
	s.prev_hash   = hash;
	s.prev_serial = command_serial;
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last >= std::chrono::seconds(5)) {
		s.last = now;
		Detail::Report(s);
	}
}

} // namespace Libs::Graphics::Lockstep

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LOCKSTEP_H_ */
