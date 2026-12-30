#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CONSTCENSUS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CONSTCENSUS_H_

// v461, KYTY_CONST_CENSUS=<hash>[,<hash>...] (diagnostic, handoff task B2): for the listed shaders,
// which inputs are the same in every draw. Per draw (CommitBindings) it takes the stage's
// flattened-SRT words, user data, buffer descriptors (all dwords) and bound buffer ranges; per
// index it tracks "same in every draw of the frame" (in every frame of the window) and "same as
// the window's first draw in every draw of the window" (60 presented frames). Each window prints
// [const-census] lines (3 windows per hash, then quiet). Nothing is changed.

#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "common/cachedGetenv.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shader.h"

#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::ConstCensus {

inline const std::vector<uint64_t>& Hashes() {
	static const std::vector<uint64_t> hashes = [] {
		std::vector<uint64_t> out;
		if (const char* value = KYTY_ENV("KYTY_CONST_CENSUS")) {
			for (const char* p = value; *p != '\0';) {
				char*      end = nullptr;
				const auto v   = std::strtoull(p, &end, 16);
				if (end == p) {
					p++;
					continue;
				}
				out.push_back(v);
				p = end;
			}
		}
		return out;
	}();
	return hashes;
}
inline bool Enabled() {
	return !Hashes().empty();
}
// KYTY_CONST_CENSUS_DELAY=<seconds> (default 160): draws before then (loading, menus) are not taken.
inline bool Started() {
	static const auto start = std::chrono::steady_clock::now();
	static const int  delay = [] {
		const char* value = KYTY_ENV("KYTY_CONST_CENSUS_DELAY");
		return value != nullptr ? std::atoi(value) : 160;
	}();
	return std::chrono::steady_clock::now() - start >= std::chrono::seconds(delay);
}
inline bool Listed(uint64_t hash) {
	for (const auto h: Hashes()) {
		if (h == hash) return true;
	}
	return false;
}

namespace Detail {

constexpr uint64_t WindowFrames = 60;
constexpr uint32_t MaxWindows   = 5;

// One kind of input (SRT words, user data, descriptor dwords, buffer ranges) as a flat vector.
struct Track {
	std::vector<uint64_t> window_ref;   // the window's first draw
	std::vector<uint8_t>  window_same;  // still the same as window_ref
	std::vector<uint64_t> frame_ref;    // this frame's first draw
	std::vector<uint8_t>  frame_same;   // same in every draw of this frame
	std::vector<uint8_t>  frames_same;  // AND over the window's frames of frame_same
	bool                  size_changed = false;

	void Draw(const std::vector<uint64_t>& v, bool first_in_window, bool first_in_frame) {
		if (first_in_window) {
			window_ref = v;
			window_same.assign(v.size(), 1);
			frames_same.assign(v.size(), 1);
			size_changed = false;
		}
		if (first_in_frame) {
			frame_ref = v;
			frame_same.assign(v.size(), 1);
		}
		if (v.size() != window_ref.size() || v.size() != frame_ref.size()) {
			size_changed = true;
			return;
		}
		for (size_t i = 0; i < v.size(); i++) {
			if (v[i] != window_ref[i]) window_same[i] = 0;
			if (v[i] != frame_ref[i]) frame_same[i] = 0;
		}
	}
	void EndFrame() {
		if (frame_same.size() != frames_same.size()) return;
		for (size_t i = 0; i < frame_same.size(); i++) frames_same[i] &= frame_same[i];
	}
	[[nodiscard]] size_t CountFrames() const {
		size_t n = 0;
		for (const auto b: frames_same) n += b;
		return n;
	}
	[[nodiscard]] size_t CountWindow() const {
		size_t n = 0;
		for (const auto b: window_same) n += b;
		return n;
	}
};

struct Shader {
	uint64_t frame        = UINT64_MAX; // presented frame of the last draw
	uint64_t window_start = UINT64_MAX;
	uint64_t draws        = 0;
	uint64_t frames       = 0;
	uint32_t windows      = 0;
	Track    srt, user, desc, ranges;
	std::vector<std::string> buffer_info; // per buffer resource: flags
	std::string              layout;      // binding order: resource index per bound buffer
};

inline std::mutex& Mutex() {
	static std::mutex mutex;
	return mutex;
}
inline std::unordered_map<uint64_t, Shader>& Shaders() {
	static std::unordered_map<uint64_t, Shader> shaders;
	return shaders;
}

inline void Print(uint64_t hash, Shader& s) {
	std::fprintf(stderr,
	             "[const-census] %016" PRIx64 " window %u: %" PRIu64 " frames, %" PRIu64
	             " draws (%.1f/f); same in every draw of each frame / same in the whole window: "
	             "srt %zu/%zu/%zu%s, user data %zu/%zu/%zu%s, buffer descriptor dwords %zu/%zu/%zu%s, "
	             "buffer ranges (base,size per binding) %zu/%zu/%zu%s\n",
	             hash, s.windows, s.frames, s.draws, s.frames != 0 ? static_cast<double>(s.draws) / s.frames : 0.0,
	             s.srt.CountFrames(), s.srt.CountWindow(), s.srt.window_ref.size(), s.srt.size_changed ? " (size changed)" : "",
	             s.user.CountFrames(), s.user.CountWindow(), s.user.window_ref.size(), s.user.size_changed ? " (size changed)" : "",
	             s.desc.CountFrames(), s.desc.CountWindow(), s.desc.window_ref.size(), s.desc.size_changed ? " (size changed)" : "",
	             s.ranges.CountFrames(), s.ranges.CountWindow(), s.ranges.window_ref.size(),
	             s.ranges.size_changed ? " (size changed)" : "");
	// Per buffer resource: descriptor constant in frame / window, range constant, and its flags.
	std::string line;
	for (size_t b = 0; b < s.buffer_info.size(); b++) {
		auto all = [](const std::vector<uint8_t>& v, size_t first, size_t count) {
			if (first + count > v.size()) return false;
			for (size_t i = first; i < first + count; i++) {
				if (v[i] == 0) return false;
			}
			return true;
		};
		const bool desc_frame  = all(s.desc.frames_same, b * 8, 8);
		const bool desc_window = all(s.desc.window_same, b * 8, 8);
		const bool rng_frame   = all(s.ranges.frames_same, b * 2, 2);
		const bool rng_window  = all(s.ranges.window_same, b * 2, 2);
		char       item[160];
		std::snprintf(item, sizeof(item), " b%zu[%s desc %c%c range %c%c]", b, s.buffer_info[b].c_str(),
		              desc_frame ? 'F' : '-', desc_window ? 'W' : '-', rng_frame ? 'F' : '-', rng_window ? 'W' : '-');
		line += item;
	}
	std::fprintf(stderr, "[const-census] %016" PRIx64 " window %u buffers (F: same in each frame, W: whole window):%s\n",
	             hash, s.windows, line.c_str());
	std::fprintf(stderr, "[const-census] %016" PRIx64 " window %u binding order (resource index per bound buffer):%s\n",
	             hash, s.windows, s.layout.c_str());
	// Which SRT words vary within a frame (indices, first 64).
	std::string vary;
	size_t      shown = 0;
	for (size_t i = 0; i < s.srt.frames_same.size() && shown < 64; i++) {
		if (s.srt.frames_same[i] == 0) {
			vary += " " + std::to_string(i);
			shown++;
		}
	}
	std::fprintf(stderr, "[const-census] %016" PRIx64 " window %u srt words that vary inside a frame:%s\n", hash,
	             s.windows, vary.empty() ? " none" : vary.c_str());
}

} // namespace Detail

// CommitBindings, per stage of a listed shader.
inline void Note(const PreparedBindings& prepared, uint64_t presented_frame) {
	const auto& program = *prepared.runtime->program;
	if (!Listed(program.shader_hash) || !Started()) return;
	const auto&     snapshot = *prepared.runtime->resources;
	std::lock_guard lock(Detail::Mutex());
	auto&           s = Detail::Shaders()[program.shader_hash];
	if (s.windows >= Detail::MaxWindows) return;
	bool first_in_window = s.window_start == UINT64_MAX;
	if (!first_in_window && presented_frame >= s.window_start + Detail::WindowFrames) {
		s.srt.EndFrame();
		s.user.EndFrame();
		s.desc.EndFrame();
		s.ranges.EndFrame();
		s.windows++;
		Detail::Print(program.shader_hash, s);
		if (s.windows >= Detail::MaxWindows) return;
		first_in_window = true;
	}
	const bool first_in_frame = first_in_window || presented_frame != s.frame;
	if (first_in_frame && !first_in_window) {
		s.srt.EndFrame();
		s.user.EndFrame();
		s.desc.EndFrame();
		s.ranges.EndFrame();
	}
	if (first_in_window) {
		s.window_start = presented_frame;
		s.draws        = 0;
		s.frames       = 0;
		s.buffer_info.clear();
		s.layout.clear();
		if (!program.bindings.descriptors.empty()) {
			for (const auto resource: program.bindings.descriptors.front().resources) {
				s.layout += " " + std::to_string(resource);
			}
		}
		for (const auto& b: program.info.buffers) {
			std::string flags;
			flags += b.read ? "r" : "";
			flags += b.written ? "w" : "";
			flags += b.atomic ? "a" : "";
			flags += b.formatted ? "f" : "";
			flags += b.scalar ? "s" : "";
			s.buffer_info.push_back(flags.empty() ? "-" : flags);
		}
	}
	if (first_in_frame) s.frames++;
	s.frame = presented_frame;
	s.draws++;
	thread_local std::vector<uint64_t> v;
	v.assign(snapshot.flattened_srt.begin(), snapshot.flattened_srt.end());
	s.srt.Draw(v, first_in_window, first_in_frame);
	v.assign(snapshot.user_data.begin(), snapshot.user_data.end());
	s.user.Draw(v, first_in_window, first_in_frame);
	v.clear();
	for (size_t i = 0; i < program.info.buffers.size(); i++) {
		for (uint32_t d = 0; d < 8; d++) {
			v.push_back(i < snapshot.buffers.size() && d < snapshot.buffers[i].dword_count ? snapshot.buffers[i].dwords[d] : 0u);
		}
	}
	s.desc.Draw(v, first_in_window, first_in_frame);
	v.clear();
	// Bound ranges by buffer resource (buffer_sources follows the binding layout's resources).
	v.assign(program.info.buffers.size() * 2, 0);
	if (!program.bindings.descriptors.empty()) {
		const auto& bound = program.bindings.descriptors.front().resources;
		for (size_t i = 0; i < prepared.buffer_sources.size() && i < bound.size(); i++) {
			if (bound[i] >= program.info.buffers.size()) continue;
			v[bound[i] * 2]      = prepared.buffer_sources[i].address;
			v[bound[i] * 2 + 1u] = prepared.buffer_sources[i].size;
		}
	}
	s.ranges.Draw(v, first_in_window, first_in_frame);
}

} // namespace Libs::Graphics::ConstCensus

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CONSTCENSUS_H_
