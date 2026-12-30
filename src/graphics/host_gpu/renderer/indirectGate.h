#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTGATE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTGATE_H_

// v490 (SyncToggle::IndGate, "indgate" / KYTY_IND_GATE=1; reviewers 11-29): every non-mesh
// indirect draw ends rendering and records an AllCommands -> DrawIndirect memory barrier before
// it (ExecutePreparedDraw), ~250-330 times a frame in the fight. That barrier is only needed when
// GPU work recorded since the last barrier covering it may have written the argument bytes.
//
// Writes: every GPU write to guest memory is marked (BufferCache::MarkGpuWritten /
// SynchronizeAndMarkWritten; CPU readbacks depend on it). Each mark stamps the pages' slots with
// the current epoch of its writer class: compute (inside a dispatch item) or other (draws,
// anything outside an item; conservative).
// Barriers: a CommandRecorder::pipelineBarrier with a global memory barrier whose destination
// covers indirect reads (dst stage AllCommands or DrawIndirect, dst access MemoryRead or
// IndirectCommandRead) advances the compute epoch when its source covers compute shaders, and
// both epochs when its source is AllCommands. Barriers recorded any other way do not advance
// anything (conservative: more barriers kept, never fewer).
// Check: the barrier is needed when any argument page's slot holds the current epoch of its class.
// Slots are a direct-mapped table without tags: a collision can only keep a barrier. Uploads of
// CPU bytes are not marks: their own barrier follows each upload copy.
// [ind-gate] every 10 s: indirect draws with the barrier skipped / kept.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace Libs::Graphics::IndirectGate {

namespace Detail {
inline constexpr uint32_t Slots = 1u << 16u;
struct State {
	std::atomic<uint32_t> compute_epoch {1}, other_epoch {1};
	std::atomic<uint32_t> big_compute {0}, big_other {0}; // epochs of writes too large to stamp
	std::atomic<uint32_t> compute_slot[Slots] {};
	std::atomic<uint32_t> other_slot[Slots] {};
	std::atomic<uint64_t> skipped {0}, kept {0};
	std::atomic<int64_t>  last_ns {0};
};
inline State& Get() {
	static State s;
	return s;
}
inline uint32_t Slot(uint64_t page) {
	return static_cast<uint32_t>((page * 0x9e3779b97f4a7c15ull) >> 48u) & (Slots - 1u);
}
inline thread_local char t_kind  = 0;
inline thread_local int  t_depth = 0;
// Marks made inside an item wait for the item's write command (a draw or dispatch recorded on
// this thread): a barrier recorded between the mark and that command (the item's own barriers)
// does not cover the write.
inline thread_local std::vector<std::pair<uint64_t, uint64_t>> t_pending;
inline bool InDispatch() {
	return t_depth > 0 && (t_kind == 'X' || t_kind == 'I');
}

inline void Stamp(uint64_t vaddr, uint64_t size, bool compute) {
	auto&          s     = Get();
	auto&          epoch = compute ? s.compute_epoch : s.other_epoch;
	auto*          slots = compute ? s.compute_slot : s.other_slot;
	const uint32_t e     = epoch.load(std::memory_order_relaxed);
	const uint64_t first = vaddr >> 12u, last = (vaddr + size - 1) >> 12u;
	if (last - first >= 512u) {
		(compute ? s.big_compute : s.big_other).store(e, std::memory_order_relaxed);
		return;
	}
	for (uint64_t page = first; page <= last; page++) {
		slots[Slot(page)].store(e, std::memory_order_relaxed);
	}
}
} // namespace Detail

// A draw or dispatch command is being recorded on this thread (CommandRecorder): the marks made
// for it take the current epochs.
inline void FlushPending() {
	if (Detail::t_pending.empty()) return;
	const bool compute = Detail::InDispatch();
	for (const auto& [vaddr, size]: Detail::t_pending) Detail::Stamp(vaddr, size, compute);
	Detail::t_pending.clear();
}

// CpuCost::Scope: the draw/dispatch item this thread runs.
inline void ItemBegin(char kind) {
	if (Detail::t_depth++ == 0) Detail::t_kind = kind;
}
inline void ItemEnd() {
	if (Detail::t_depth == 1) FlushPending(); // marks with no write command recorded after them
	if (Detail::t_depth > 0 && --Detail::t_depth == 0) Detail::t_kind = 0;
}

// A GPU write to guest memory was marked (always tracked: cheap, and the gate may switch on).
inline void NoteWrite(uint64_t vaddr, uint64_t size) {
	if (size == 0) return;
	if (Detail::t_depth > 0 && Detail::t_pending.size() < 4096u) {
		Detail::t_pending.emplace_back(vaddr, size);
		return;
	}
	Detail::Stamp(vaddr, size, Detail::InDispatch());
}

// CommandRecorder::pipelineBarrier: a global memory barrier recorded on this command stream.
// stage/access values are the raw Vulkan bits.
inline void NoteBarrier(uint32_t src_stages, uint32_t dst_stages, uint32_t dst_access) {
	constexpr uint32_t AllCommands  = 0x00010000u; // VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
	constexpr uint32_t DrawIndirect = 0x00000002u; // VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT
	constexpr uint32_t Compute      = 0x00000800u; // VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
	constexpr uint32_t IndirectRead = 0x00000001u; // VK_ACCESS_INDIRECT_COMMAND_READ_BIT
	constexpr uint32_t MemoryRead   = 0x00008000u; // VK_ACCESS_MEMORY_READ_BIT
	if ((dst_stages & (AllCommands | DrawIndirect)) == 0 || (dst_access & (IndirectRead | MemoryRead)) == 0) {
		return;
	}
	auto& s = Detail::Get();
	if ((src_stages & AllCommands) != 0) {
		s.compute_epoch.fetch_add(1, std::memory_order_relaxed);
		s.other_epoch.fetch_add(1, std::memory_order_relaxed);
	} else if ((src_stages & Compute) != 0) {
		s.compute_epoch.fetch_add(1, std::memory_order_relaxed);
	}
}

// Whether an indirect read of [vaddr, vaddr + size) still needs a barrier.
inline bool NeedsBarrier(uint64_t vaddr, uint64_t size) {
	auto&          s  = Detail::Get();
	const uint32_t ce = s.compute_epoch.load(std::memory_order_relaxed);
	const uint32_t oe = s.other_epoch.load(std::memory_order_relaxed);
	if (s.big_compute.load(std::memory_order_relaxed) == ce || s.big_other.load(std::memory_order_relaxed) == oe) {
		return true;
	}
	const uint64_t first = vaddr >> 12u, last = (vaddr + (size != 0 ? size : 1) - 1) >> 12u;
	for (uint64_t page = first; page <= last; page++) {
		const auto slot = Detail::Slot(page);
		if (s.compute_slot[slot].load(std::memory_order_relaxed) == ce ||
		    s.other_slot[slot].load(std::memory_order_relaxed) == oe) {
			return true;
		}
	}
	return false;
}

inline void NoteDecision(bool skipped) {
	auto& s = Detail::Get();
	(skipped ? s.skipped : s.kept).fetch_add(1, std::memory_order_relaxed);
	const auto now  = std::chrono::steady_clock::now().time_since_epoch().count();
	auto       last = s.last_ns.load(std::memory_order_relaxed);
	if (last == 0) {
		s.last_ns.store(now, std::memory_order_relaxed);
		return;
	}
	if (now - last >= 10'000'000'000ll && s.last_ns.compare_exchange_strong(last, now)) {
		std::fprintf(stderr, "[ind-gate] 10 s: indirect draws barrier skipped %llu, kept %llu\n",
		             static_cast<unsigned long long>(s.skipped.exchange(0)),
		             static_cast<unsigned long long>(s.kept.exchange(0)));
	}
}

} // namespace Libs::Graphics::IndirectGate

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTGATE_H_ */
