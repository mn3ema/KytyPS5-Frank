#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RUNSEQ_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RUNSEQ_H_

// w232 (diagnostics), KYTY_RUN_SEQ=<hash,...>: the order of the dispatches in the runs (dispatchRun.h) that hold one of these
// compute shaders, every 10 s the most frequent, and the registers and tables of the shaders themselves. A dispatch
// RunMerge took is not seen. GPU-command thread, under the renderer mutex.

#include "common/cachedGetenv.h"
#include "graphics/host_gpu/renderer/render.h"
#include "kernel/memory.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace Libs::Graphics::RunSeq {

inline const std::vector<uint64_t>& Hashes() {
	static const std::vector<uint64_t> hashes = [] {
		std::vector<uint64_t> list;
		for (const char* p = KYTY_ENV("KYTY_RUN_SEQ"); p != nullptr && *p != '\0';) {
			char*      end   = nullptr;
			const auto value = std::strtoull(p, &end, 16);
			if (end == p) {
				p++;
				continue;
			}
			list.push_back(value);
			p = end;
		}
		return list;
	}();
	return hashes;
}

inline void Note(const HW::ComputeShaderInfo& cs, uint64_t hash, uint32_t x, bool threads, bool continues) {
	if (Hashes().empty()) return;
	static thread_local std::vector<uint64_t>           run;
	static thread_local std::map<std::string, uint64_t> seen;
	static thread_local uint64_t                        runs = 0, wanted = 0, singles = 0;
	static thread_local auto                            told = std::chrono::steady_clock::now();
	const auto listed = [](uint64_t h) { return std::find(Hashes().begin(), Hashes().end(), h) != Hashes().end(); };
	if (!continues && !run.empty()) {
		runs++;
		uint64_t most = 0;
		if (std::any_of(run.begin(), run.end(), listed)) {
			std::string text;
			uint32_t    parts = 0;
			for (size_t i = 0; i < run.size();) {
				size_t j = i;
				while (j < run.size() && run[j] == run[i]) j++;
				if (listed(run[i])) {
					wanted += j - i;
					most = std::max<uint64_t>(most, j - i);
					if (j - i == 1) singles++;
				}
				if (parts++ < 14) {
					char part[40];
					std::snprintf(part, sizeof(part), " %04llxx%zu", static_cast<unsigned long long>(run[i] >> 48u), j - i);
					text += part;
				}
				i = j;
			}
			if (parts > 14) text += " ...(" + std::to_string(parts) + " parts)";
			if (seen.size() < 4096 || seen.contains(text)) seen[text]++;
		}
		run.clear();
	}
	run.push_back(hash);
	if (listed(hash)) {
		static thread_local std::map<uint64_t, uint64_t> counts;
		const auto                                       n = counts[hash]++;
		if (n < 4 || (n % 20011u) == 0) {
			const auto*    v = cs.cs_user_sgpr.value;
			std::string    text;
			char           word[16];
			const uint32_t count = std::min<uint32_t>(cs.cs_user_sgpr.count, 16u);
			for (uint32_t i = 0; i < count; i++) {
				std::snprintf(word, sizeof(word), " %08x", v[i]);
				text += word;
			}
			if (count >= 14) {
				const uint64_t table = uint64_t {v[12]} | (uint64_t {v[13]} << 32u);
				uint32_t       t[12] {}, c[8] {}, g[4] {};
				if (LibKernel::Memory::TryReadBacking(table, t, sizeof(t))) {
					text += " | table";
					for (const auto w: t) {
						std::snprintf(word, sizeof(word), " %08x", w);
						text += word;
					}
					const auto base = [](const uint32_t* d) { return uint64_t {d[0]} | (uint64_t {d[1] & 0xffffu} << 32u); };
					if (LibKernel::Memory::TryReadBacking(base(t + 4), c, sizeof(c))) {
						text += " | constants";
						for (const auto w: c) {
							std::snprintf(word, sizeof(word), " %08x", w);
							text += word;
						}
					}
					if (LibKernel::Memory::TryReadBacking(base(t + 8) + 0x620u, g, sizeof(g))) {
						text += " | objects";
						for (const auto w: g) {
							std::snprintf(word, sizeof(word), " %08x", w);
							text += word;
						}
					}
				}
			}
			std::fprintf(stderr, "[run-seq] %016llx #%llu groups %u%s, %u registers:%s\n", static_cast<unsigned long long>(hash),
			             static_cast<unsigned long long>(n), x, threads ? " (threads)" : "", cs.cs_user_sgpr.count, text.c_str());
		}
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - told < std::chrono::seconds(10)) return;
	told = now;
	std::vector<std::pair<uint64_t, std::string>> top;
	uint64_t                                      with = 0;
	for (const auto& [text, n]: seen) {
		top.emplace_back(n, text);
		with += n;
	}
	std::sort(top.rbegin(), top.rend());
	std::fprintf(stderr, "[run-seq] 10 s: %llu runs, %llu with the listed shaders, %llu of their dispatches, %llu alone between others, %zu orders\n",
	             static_cast<unsigned long long>(runs), static_cast<unsigned long long>(with), static_cast<unsigned long long>(wanted),
	             static_cast<unsigned long long>(singles), seen.size());
	for (size_t i = 0; i < top.size() && i < 8; i++) {
		std::fprintf(stderr, "[run-seq]   %llu:%s\n", static_cast<unsigned long long>(top[i].first), top[i].second.c_str());
	}
	seen.clear();
	runs = wanted = singles = 0;
}

} // namespace Libs::Graphics::RunSeq

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RUNSEQ_H_
