#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EMPTYDRAWS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EMPTYDRAWS_H_

// KYTY_EMPTY_DRAWS=1 (measurement only, w248): DRAW_INDIRECT mesh draws take their counts from the GPU,
// which writes 0 for an object it culled. Such a draw costs the GPU thread as much as a visible one.
// [empty-draws] every 5 s: how many of them draw nothing, by vertex shader, and for how many the GPU had
// finished the tick that wrote the counts when the draw was translated (the most an exact skip could reach).
// The converted commands are copied to host memory in the same command buffer; nothing is skipped.

#include "common/cachedGetenv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/emptySkip.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::EmptyDraws {

inline bool Enabled() {
	static const bool on = [] {
		const char* v = KYTY_ENV("KYTY_EMPTY_DRAWS");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

struct Item {
	uint64_t offset = 0; // in the ring of converted commands, and in the copy
	uint64_t tick   = 0; // of the copy
	uint64_t hash   = 0; // 0: converted, never drawn
	bool     known  = false; // the counts' writer had finished when the draw was translated
	bool     writer = false; // the writer's tick was on record
	bool     open   = false; // the writer is in the command buffer still being recorded (GPT's point 2)
	uint64_t ns     = 0;     // the thread's time for the whole draw packet
	uint64_t serial = 0;
	EmptySkip::Answer answer = EmptySkip::Answer::Unknown; // w249, what the skip said about this draw
};
struct Shader {
	uint64_t draws = 0, empty = 0, empty_known = 0, known = 0, no_writer = 0, open = 0, ns = 0, empty_ns = 0, known_ns = 0;
};
// GPU thread only.
struct State {
	std::unique_ptr<Buffer>              copy;
	std::deque<Item>                     items;
	std::unordered_map<uint64_t, Shader> shaders;
	uint64_t                             lost = 0, unused = 0, packets = 0, serial = 0, last_drawn = 0;
	std::chrono::steady_clock::time_point begin;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static State state;
	return state;
}

inline void Collect(CommandScheduler& scheduler) {
	auto& s = Get();
	while (!s.items.empty() && scheduler.IsFree(s.items.front().tick)) {
		const auto& i = s.items.front();
		if (i.hash == 0) {
			s.unused++;
		} else {
			uint32_t groups[3] {};
			s.copy->Invalidate(i.offset, sizeof(groups));
			std::memcpy(groups, s.copy->Mapped().data() + i.offset, sizeof(groups));
			auto& sh = s.shaders[i.hash];
			const bool empty = groups[0] == 0 || groups[1] == 0 || groups[2] == 0;
			EmptySkip::Compare(i.answer, empty, i.hash);
			sh.draws++;
			sh.empty += empty;
			sh.known += i.known;
			sh.empty_known += empty && i.known;
			sh.no_writer += !i.writer;
			sh.open += empty && i.open;
			sh.ns += i.ns;
			sh.empty_ns += empty ? i.ns : 0;
			sh.known_ns += empty && i.known ? i.ns : 0;
		}
		s.items.pop_front();
	}
	const auto now = std::chrono::steady_clock::now();
	const auto sec = std::chrono::duration<double>(now - s.last).count();
	if (sec < 5.0) return;
	s.last = now;
	std::vector<std::pair<uint64_t, Shader>> all(s.shaders.begin(), s.shaders.end());
	std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.second.draws > b.second.draws; });
	Shader t;
	for (const auto& [h, x]: all) {
		t.draws += x.draws, t.empty += x.empty, t.known += x.known, t.empty_known += x.empty_known, t.no_writer += x.no_writer, t.open += x.open, t.ns += x.ns, t.empty_ns += x.empty_ns, t.known_ns += x.known_ns;
	}
	if (t.draws == 0) return;
	std::fprintf(stderr, "[empty-draws] %.1f s: %.0f draws/s with GPU counts, empty %.0f/s, counts' writer done at the draw %.0f/s, "
	             "empty and done %.0f/s, writer unknown %.0f/s; converted and not drawn %llu, ring reused too early %llu\n",
	             sec, t.draws / sec, t.empty / sec, t.known / sec, t.empty_known / sec, t.no_writer / sec,
	             static_cast<unsigned long long>(s.unused), static_cast<unsigned long long>(s.lost));
	std::fprintf(stderr, "[empty-draws]   thread time: these draws %.1f ms/s, empty ones %.1f, empty and done %.1f (the ceiling); empty with "
	             "the writer not even submitted %.0f/s; DRAW_INDIRECT packets with GPU counts %.0f/s\n",
	             t.ns / sec / 1e6, t.empty_ns / sec / 1e6, t.known_ns / sec / 1e6, t.open / sec, s.packets / sec);
	for (size_t i = 0; i < all.size() && i < 8; i++) {
		const auto& x = all[i].second;
		std::fprintf(stderr, "[empty-draws]   %016llx %.0f/s, empty %.0f/s, empty and done %.0f/s\n",
		             static_cast<unsigned long long>(all[i].first), x.draws / sec, x.empty / sec, x.empty_known / sec);
	}
	s.shaders.clear();
	s.unused = s.lost = s.packets = 0;
}

// Outside rendering, after the conversions and their barrier to the indirect read: copy the commands.
inline void Converted(GraphicContext& graphics, CommandScheduler& scheduler, const CommandRecorder& command,
                      vk::Buffer ring, uint64_t ring_bytes, const std::vector<uint64_t>& offsets) {
	auto& s = Get();
	Collect(scheduler);
	if (!s.copy) {
		s.copy = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0,
		                                  vk::BufferUsageFlagBits::eTransferDst, ring_bytes);
	}
	// An entry the ring takes again before its copy was read: forget the old one.
	std::vector<vk::BufferCopy> regions;
	for (const auto offset: offsets) {
		if (s.items.size() >= ring_bytes / 16u - 64u) {
			s.items.pop_front();
			s.lost++;
		}
		regions.push_back({offset, offset, 16});
		Item item;
		item.offset = offset;
		item.tick   = scheduler.CurrentTick();
		item.serial = ++s.serial;
		s.items.push_back(item);
	}
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0,
	                        nullptr, 0, nullptr);
	command.copyBuffer(ring, s.copy->Handle(), static_cast<uint32_t>(regions.size()), regions.data());
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, 1, &after, 0, nullptr, 0,
	                        nullptr);
}

// The draw of the converted command at `offset` is translated now; the counts' writer ran in write_tick (0: unknown).
inline void Drawn(CommandScheduler& scheduler, uint64_t offset, uint64_t hash, uint64_t write_tick) {
	auto& s = Get();
	for (auto i = s.items.rbegin(); i != s.items.rend(); ++i) {
		if (i->offset == offset) {
			i->hash   = hash;
			i->writer = write_tick != 0;
			i->answer = EmptySkip::Get().last;
			i->open   = write_tick != 0 && write_tick == scheduler.CurrentTick();
			s.last_drawn = i->serial;
			i->known  = write_tick != 0 && scheduler.IsFree(write_tick);
			return;
		}
	}
}

// Around one DRAW_INDIRECT packet (graphicsRun.cpp).
struct Packet {
	bool on = Enabled();
	Packet() {
		if (!on) return;
		auto& s      = Get();
		s.last_drawn = 0;
		s.packets++;
		s.begin = std::chrono::steady_clock::now();
	}
	~Packet() {
		if (!on) return;
		auto& s = Get();
		if (s.last_drawn == 0) return;
		const auto ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - s.begin).count());
		for (auto i = s.items.rbegin(); i != s.items.rend(); ++i) {
			if (i->serial == s.last_drawn) {
				i->ns = ns;
				return;
			}
		}
	}
};

} // namespace Libs::Graphics::EmptyDraws

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EMPTYDRAWS_H_
