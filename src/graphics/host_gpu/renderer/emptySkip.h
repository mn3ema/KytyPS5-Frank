#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EMPTYSKIP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EMPTYSKIP_H_

// KYTY_EMPTY_SKIP (w249): 1 = check, 2 = skip, else off. Needs KYTY_BUFFER_PEEK=1. A DRAW_INDIRECT whose GPU-written
// count is 0 draws nothing; when that count is already known here, the draw need not be translated.
//
// The 4 KB blocks that held draw arguments are remembered. When a command buffer that wrote one of them is about to
// be submitted, the block is copied to host memory at its end, behind every write of that command buffer. A draw
// takes the newest copy of its block, only if no later write to the block was noted and the GPU has finished the
// copy; nothing ever waits. Bytes the GPU did not write last are read from guest memory.
// Check mode skips nothing: emptyDraws.h compares the answer with the command the GPU really converted
// ([empty-skip] wrong=). GPU thread only.

#include "common/cachedGetenv.h"
#include "graphics/host_gpu/renderer/cache/bufferPeek.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

namespace Libs::Graphics::EmptySkip {

inline int Mode() {
	static const int mode = [] {
		const char* v = KYTY_ENV("KYTY_EMPTY_SKIP");
		return v != nullptr && BufferPeek::Enabled() ? std::atoi(v) : 0;
	}();
	return mode;
}

inline constexpr uint64_t BlockBytes = 4096;
inline constexpr uint32_t Slots      = 2048; // 8 MB of host memory
inline constexpr size_t   MaxBlocks  = 512;

enum class Answer : uint8_t { Unknown, Empty, Draws };

struct Block {
	uint64_t write_tick = 0; // the newest noted GPU write to it
	uint64_t copy_tick  = 0;
	uint32_t slot       = 0;
	uint64_t last_use   = 0; // draw serial
};
struct State {
	std::map<uint64_t, Block> blocks;
	std::vector<uint64_t>     written; // written in the open command buffer
	std::vector<uint64_t>     slot_ticks = std::vector<uint64_t>(Slots, 0);
	std::unique_ptr<Buffer>   copy;
	uint32_t                  next = 0;
	uint64_t                  serial = 0;
	Answer                    last   = Answer::Unknown; // for the draw being translated (check mode)
	uint64_t draws = 0, empty = 0, visible = 0, pending = 0, no_copy = 0, guest = 0, copies = 0, no_buffer = 0, no_slot = 0;
	uint64_t compared = 0, wrong = 0;
	std::chrono::steady_clock::time_point report = std::chrono::steady_clock::now();
};
inline State& Get() {
	static State state;
	return state;
}

// A GPU write to [address, address + size) was recorded in the open command buffer.
inline void NoteWrite(uint64_t address, uint64_t size, uint64_t tick) {
	if (Mode() == 0 || size == 0) return;
	auto& s = Get();
	if (s.blocks.empty()) return;
	const auto end = address + size;
	for (auto it = s.blocks.lower_bound(address & ~(BlockBytes - 1u)); it != s.blocks.end() && it->first < end; ++it) {
		if (it->second.write_tick != tick) {
			it->second.write_tick = tick;
			s.written.push_back(it->first);
		}
	}
}

// Before the open command buffer ends. end_rendering() closes the pass; recorder() is only asked for with work to do.
template <class Scheduler, class EndRendering, class GetRecorder>
void BeforeSubmit(GraphicContext& graphics, Scheduler& scheduler, EndRendering&& end_rendering, GetRecorder&& recorder) {
	if (Mode() == 0) return;
	auto& s = Get();
	if (s.written.empty()) return;
	const auto tick  = scheduler.CurrentTick();
	bool       begun = false;
	if (!s.copy) {
		s.copy = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
		                                  uint64_t {Slots} * BlockBytes);
	}
	for (const auto address: s.written) {
		const auto found = s.blocks.find(address);
		if (found == s.blocks.end()) continue;
		const auto* source = BufferPeek::Peek(address, BlockBytes);
		if (source == nullptr) {
			s.no_buffer++;
			continue;
		}
		if (s.slot_ticks[s.next] != 0 && !scheduler.IsFree(s.slot_ticks[s.next])) {
			s.no_slot++;
			continue;
		}
		if (!begun) {
			begun = true;
			end_rendering();
			vk::MemoryBarrier before {};
			before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
			before.dstAccessMask = vk::AccessFlagBits::eTransferRead;
			recorder().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 1, &before,
			                           0, nullptr, 0, nullptr);
		}
		const vk::BufferCopy region {address - source->cpu_address, uint64_t {s.next} * BlockBytes, BlockBytes};
		recorder().copyBuffer(vk::Buffer(reinterpret_cast<VkBuffer>(source->handle)), s.copy->Handle(), region);
		// Whoever had this slot loses its copy.
		for (auto& [other, block]: s.blocks) {
			if (block.copy_tick != 0 && block.slot == s.next) block.copy_tick = 0;
		}
		s.slot_ticks[s.next]    = tick;
		found->second.slot      = s.next;
		found->second.copy_tick = tick;
		s.next                  = (s.next + 1u) % Slots;
		s.copies++;
	}
	s.written.clear();
	if (begun) {
		vk::MemoryBarrier after {};
		after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask = vk::AccessFlagBits::eHostRead;
		recorder().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {}, 1, &after, 0, nullptr, 0,
		                           nullptr);
	}
}

inline void Report() {
	auto&      s   = Get();
	const auto now = std::chrono::steady_clock::now();
	const auto sec = std::chrono::duration<double>(now - s.report).count();
	if (sec < 5.0) return;
	s.report = now;
	std::fprintf(stderr, "[empty-skip] mode %d: %.0f draws/s: known empty %.0f, known not empty %.0f, copy not finished %.0f, no copy %.0f "
	             "(read from guest memory %.0f) | %zu blocks, %.0f copies/s, no buffer %llu, no slot %llu | compared %llu, wrong=%llu\n",
	             Mode(), s.draws / sec, s.empty / sec, s.visible / sec, s.pending / sec, s.no_copy / sec, s.guest / sec, s.blocks.size(),
	             s.copies / sec, static_cast<unsigned long long>(s.no_buffer), static_cast<unsigned long long>(s.no_slot),
	             static_cast<unsigned long long>(s.compared), static_cast<unsigned long long>(s.wrong));
	s.draws = s.empty = s.visible = s.pending = s.no_copy = s.guest = s.copies = s.no_buffer = s.no_slot = 0;
}

// The draw whose vertex and instance counts are at `args`: does it draw anything?
template <class Cache, class Scheduler>
Answer Ask(Cache& cache, Scheduler& scheduler, uint64_t args) {
	auto& s = Get();
	Report();
	s.draws++;
	s.serial++;
	s.last             = Answer::Unknown;
	const auto address = args & ~(BlockBytes - 1u);
	if (args + 8u > address + BlockBytes) return s.last;
	auto found = s.blocks.find(address);
	if (found == s.blocks.end()) {
		if (s.blocks.size() >= MaxBlocks) { // forget the one not used for longest
			s.blocks.erase(std::min_element(s.blocks.begin(), s.blocks.end(),
			                                [](const auto& a, const auto& b) { return a.second.last_use < b.second.last_use; }));
		}
		found = s.blocks.emplace(address, Block {}).first;
		// Writes before now were not noted: known only from the next write on.
		found->second.write_tick = scheduler.CurrentTick();
		s.written.push_back(address);
	}
	auto& block    = found->second;
	block.last_use = s.serial;
	uint32_t counts[2] {};
	if (!cache.HasGpuDirtyBytes(args, sizeof(counts))) {
		if (!cache.IsCleanForConcurrentRead(args, sizeof(counts))) {
			s.no_copy++;
			return s.last;
		}
		std::memcpy(counts, reinterpret_cast<const void*>(args), sizeof(counts));
		s.guest++;
	} else {
		if (cache.IsRegionCpuModified(args, sizeof(counts)) || block.copy_tick == 0) {
			s.no_copy++;
			return s.last;
		}
		if (block.write_tick > block.copy_tick || !scheduler.IsFree(block.copy_tick)) {
			s.pending++;
			return s.last;
		}
		const auto offset = uint64_t {block.slot} * BlockBytes + (args - address);
		s.copy->Invalidate(offset, sizeof(counts));
		std::memcpy(counts, s.copy->Mapped().data() + offset, sizeof(counts));
	}
	s.last = counts[0] == 0 || counts[1] == 0 ? Answer::Empty : Answer::Draws;
	(s.last == Answer::Empty ? s.empty : s.visible)++;
	return s.last;
}

// Check mode: what the GPU converted for a draw against the answer it got.
inline void Compare(Answer answer, bool empty, uint64_t shader) {
	if (answer == Answer::Unknown) return;
	auto& s = Get();
	s.compared++;
	if ((answer == Answer::Empty) != empty && s.wrong++ < 20) {
		std::fprintf(stderr, "[empty-skip] WRONG: said %s, the GPU converted %s (shader %016llx)\n",
		             answer == Answer::Empty ? "empty" : "not empty", empty ? "nothing" : "a draw",
		             static_cast<unsigned long long>(shader));
	}
}

} // namespace Libs::Graphics::EmptySkip

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_EMPTYSKIP_H_
