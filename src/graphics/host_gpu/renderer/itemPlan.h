#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_ITEMPLAN_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_ITEMPLAN_H_

// R2 step 1 (docs/parallel_apply_design_20261127.md, KYTY_ITEM_PLAN_CHECK=1; off by default): the
// draw-prep scanner thread acts as the first worker. After its SRT walk it builds part of the item's
// plan with read-only lookups only, and the GPU thread compares it with what it computes.
// Part 1: textures. For each texture binding of the stage, the image description (as ResolveTexture)
// and the lock-free image lookup (TextureCache::PeekImageShared). The GPU thread compares the plan's
// image with FindImage's answer in PrepareBindings.
// [item-plan] every 10 s: textures planned / agreeing / differing / not plannable (dynamic class,
// null, no published program, lookup says "needs the owner"), and the plans that reached the GPU thread.

#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "common/cachedGetenv.h"
#include "graphics/host_gpu/renderer/itemPlanTypes.h"
#include "graphics/host_gpu/renderer/syncToggle.h"
#include "common/frameSkips.h"
#include "graphics/host_gpu/renderer/frameAb.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>

namespace ShaderRecompiler::IR {
struct ImageResource;
struct DescriptorValue;
} // namespace ShaderRecompiler::IR

namespace Libs::Graphics::ItemPlan {

inline bool CheckEnabled() {
	static const bool on = [] {
		const char* v = KYTY_ENV("KYTY_ITEM_PLAN_CHECK");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}

// Plans are built (scanner) and kept (GPU thread) when checked or consumed.
// v519 (reviewers 11-30): KYTY_ITEM_PLAN_BLOCKS=N alternates plan use every N guest frames (on in odd
// blocks), so on and off sample the same scene; [item-plan-ab] reports the GPU thread's CPU cycles
// (QueryThreadCycleTime: immune to clock changes) per frame and per prepared stage for each.
inline uint64_t Blocks() {
	return FrameAb::Blocks();
}
inline bool BlockOn(uint64_t flip) {
	return FrameAb::BlockOn(flip);
}
// v520 ceiling test (KYTY_BIND_DOUBLE=1 with KYTY_ITEM_PLAN_BLOCKS=N): in the on blocks the GPU thread
// runs each draw's and direct dispatch's binding preparation twice (the first into scratch bindings,
// thrown away), so on minus off in [item-plan-ab] is what that preparation costs: the most a binding
// worker could take off this thread. No plans are built or used in this mode.
inline bool DoubleMode() {
	static const bool on = [] {
		const char* v = KYTY_ENV("KYTY_BIND_DOUBLE");
		return v != nullptr && (v[0] == '1' || v[0] == '2');
	}();
	return on;
}
// v522: KYTY_BIND_DOUBLE=2 doubles only PrepareBindings (texture resolution, samplers, image lookups),
// not FindBuffers / RebindImages / RebindBuffers.
inline bool DoublePrepareOnly() {
	static const bool on = [] {
		const char* v = KYTY_ENV("KYTY_BIND_DOUBLE");
		return v != nullptr && v[0] == '2';
	}();
	return on;
}
inline bool& Doubling() { // set while the throw-away copy runs (its stages are not counted)
	static thread_local bool d = false;
	return d;
}
// v521: the blocks drive the plans only with KYTY_ITEM_PLAN_AB=1 (they may drive sync-toggle modes instead).
inline bool PlanAb() {
	static const bool on = [] {
		const char* v = KYTY_ENV("KYTY_ITEM_PLAN_AB");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}
inline bool Build() {
	return !DoubleMode() && (CheckEnabled() || SyncToggle::ItemPlanConfigured() || (Blocks() != 0 && PlanAb()));
}
// v514: the GPU thread uses the plan's buffer sources in FindBuffers (KYTY_ITEM_PLAN=1, or the
// "itemplan" sync-toggle mode while on, or the odd blocks of KYTY_ITEM_PLAN_BLOCKS).
inline bool Consume() {
	if (DoubleMode()) return false;
	if (Blocks() != 0 && PlanAb()) return BlockOn(Common::FrameSkips::g_guest_flips.load(std::memory_order_relaxed));
	return SyncToggle::ItemPlanConsume();
}
// The GPU thread's CPU cycles so far (timeline.cpp, Windows: QueryThreadCycleTime).
uint64_t ThreadCycles();

// The descriptions of the FindImage calls ResolveStageTexture makes for a binding, in order, with
// their exact_format argument (descriptors.cpp). Returns how many (1, or 2 for a dynamic binding).
int BuildTextureDescs(const ShaderRecompiler::IR::ImageResource&   resource,
                      const ShaderRecompiler::IR::DescriptorValue& value, TextureCache::ImageDesc desc[2],
                      bool exact_format[2]);

namespace Detail {
struct Ab {
	uint64_t frames = 0, cycles = 0, stages = 0;
};
struct AbState {
	Ab       mode[2];
	uint64_t last_cycles = 0, stages = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline AbState& AbS() {
	static thread_local AbState s;
	return s;
}
struct Stats {
	std::atomic<uint64_t> planned {0}, not_plannable {0}, owner {0}, no_program {0};
	std::atomic<uint64_t> compared {0}, agree {0}, differ {0}, plans_used {0}, plans_mismatch {0};
	std::atomic<uint64_t> buf_planned {0}, buf_unknown {0}, buf_compared {0}, buf_agree {0}, buf_differ {0};
	std::atomic<uint64_t> consumed {0}, consume_stale {0}, consume_none {0}, tex_consumed {0}, tex_valid {0}, tex_invalid {0};
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline Stats& S() {
	static Stats s;
	return s;
}
// v516: plans are kept per program-cache entry, keyed by the entry's resource snapshot address
// (runtime.resources), so a draw that reuses its entry's refresh without a new take finds its plan.
inline constexpr size_t Slots = 512;
struct Slot {
	const void* resources = nullptr;
	StagePlan   plan;
};
struct Current {
	Slot                slots[Slots];
	ImageId             finds[2] {};
	int                 find_count = 0;
	const PlannedImage* armed      = nullptr; // v517: the binding whose FindImage calls may use the plan
};
inline Current& C() {
	static thread_local Current c;
	return c;
}
inline Slot& SlotFor(const void* resources) {
	const auto h = (reinterpret_cast<uintptr_t>(resources) >> 4u) * 0x9e3779b97f4a7c15ull;
	return C().slots[(h >> 40u) % Slots];
}
} // namespace Detail

// Scanner: counters for what it planned.
inline void NotePlanned(const PlannedImage& p) {
	auto& s = Detail::S();
	bool  found = p.count > 0;
	for (int k = 0; k < p.count; k++) found = found && p.kind[k] == 3;
	if (p.count == 0) {
		s.not_plannable.fetch_add(1, std::memory_order_relaxed);
	} else if (!found) {
		s.owner.fetch_add(1, std::memory_order_relaxed);
	} else {
		s.planned.fetch_add(1, std::memory_order_relaxed);
	}
}
inline void NoteNoProgram() {
	Detail::S().no_program.fetch_add(1, std::memory_order_relaxed);
}

// GPU thread: the entry's refresh was made here (not by the scanner): its plan is gone.
inline void Invalidate(const void* resources) {
	auto& slot = Detail::SlotFor(resources);
	if (slot.resources == resources) slot.resources = nullptr;
}
// GPU thread: the scanner's refresh with this plan was swapped into the entry (no allocation: the
// result gets the slot's old buffers back and the scanner refills them).
inline void Take(const void* resources, StagePlan& plan) {
	auto& slot = Detail::SlotFor(resources);
	if (plan.program == nullptr) {
		if (slot.resources == resources) slot.resources = nullptr;
		return;
	}
	slot.resources         = resources;
	slot.plan.program      = plan.program;
	slot.plan.buffer_epoch = plan.buffer_epoch;
	slot.plan.images.swap(plan.images);
	slot.plan.buffers.swap(plan.buffers);
	plan.program = nullptr;
}
inline const StagePlan* Current(const void* resources, const void* program) {
	const auto& slot = Detail::SlotFor(resources);
	if (slot.resources != resources) return nullptr;
	if (slot.plan.program != program) {
		Detail::S().plans_mismatch.fetch_add(1, std::memory_order_relaxed);
		return nullptr;
	}
	Detail::S().plans_used.fetch_add(1, std::memory_order_relaxed);
	return &slot.plan;
}
// GPU thread: the current plan without counting (FindBuffers, after PrepareBindings counted it).
inline const StagePlan* Peek(const void* resources, const void* program) {
	const auto& slot = Detail::SlotFor(resources);
	return slot.resources == resources && slot.plan.program == program ? &slot.plan : nullptr;
}
inline void NoteBufferPlanned(int kind) {
	(kind == -2 ? Detail::S().buf_unknown : Detail::S().buf_planned).fetch_add(1, std::memory_order_relaxed);
}
// GPU thread: FindBuffers' source i against the plan.
inline void CompareBuffer(const PlannedBuffer& planned, uint64_t address, uint64_t size, bool has_id,
                          Common::SlotId id) {
	auto& s = Detail::S();
	if (planned.kind == -2) return;
	s.buf_compared.fetch_add(1, std::memory_order_relaxed);
	const bool agree = planned.address == address && planned.size == size &&
	                   (planned.kind == 3 ? has_id && planned.id == id : !has_id || planned.kind == 0);
	if (agree) {
		s.buf_agree.fetch_add(1, std::memory_order_relaxed);
	} else if (s.buf_differ.fetch_add(1, std::memory_order_relaxed) < 8) {
		std::fprintf(stderr,
		             "[item-plan] buffer differs: plan 0x%llx+0x%llx kind %d %u/%u, FindBuffers 0x%llx+0x%llx %s "
		             "%u/%u\n",
		             static_cast<unsigned long long>(planned.address), static_cast<unsigned long long>(planned.size),
		             planned.kind, planned.id.index, planned.id.generation, static_cast<unsigned long long>(address),
		             static_cast<unsigned long long>(size), has_id ? "id" : "none", id.index, id.generation);
	}
}

inline void NoteConsumed(int what) { // 1 used, 0 stale, -1 no plan for this entry and program
	(what > 0 ? Detail::S().consumed : what == 0 ? Detail::S().consume_stale : Detail::S().consume_none)
	    .fetch_add(1, std::memory_order_relaxed);
}

// GPU thread: FindResolvedTexture's FindImage answer (before a stencil association swap).
inline void ResetFinds() {
	Detail::C().find_count = 0;
	Detail::C().armed      = nullptr;
}
// v517: the next FindImage calls of this binding may use its plan (consume mode).
inline void Arm(const PlannedImage* planned) {
	Detail::C().armed = planned;
}
// FindImage: whether an offered plan was still valid.
inline void NotePlannedFind(bool valid) {
	(valid ? Detail::S().tex_valid : Detail::S().tex_invalid).fetch_add(1, std::memory_order_relaxed);
}
// FindResolvedTexture: the plan for the FindImage call about to be made (the find_count-th), if any.
inline bool NextFind(const ImagePeek::Token*& token, ImageId& id) {
	auto& c = Detail::C();
	if (c.armed == nullptr || c.find_count >= c.armed->count || c.armed->kind[c.find_count] != 3) return false;
	token = &c.armed->token[c.find_count];
	id    = c.armed->id[c.find_count];
	return true;
}
inline void NoteFind(ImageId id) {
	auto& c = Detail::C();
	if (c.armed != nullptr && c.find_count < 2) Detail::S().tex_consumed.fetch_add(1, std::memory_order_relaxed);
	if (c.find_count < 2) c.finds[c.find_count] = id;
	c.find_count++;
}

// After ResolveStageTexture: the plan's lookups against the FindImage calls it made.
inline void CompareFinds(const PlannedImage& planned) {
	auto& s = Detail::S();
	auto& c = Detail::C();
	if (planned.count == 0) return;
	bool all_found = true;
	for (int k = 0; k < planned.count; k++) all_found = all_found && planned.kind[k] == 3;
	if (!all_found) return;
	s.compared.fetch_add(1, std::memory_order_relaxed);
	bool agree = c.find_count == planned.count;
	for (int k = 0; agree && k < planned.count; k++) agree = planned.id[k] == c.finds[k];
	if (agree) {
		s.agree.fetch_add(1, std::memory_order_relaxed);
	} else if (s.differ.fetch_add(1, std::memory_order_relaxed) < 8) {
		std::fprintf(stderr, "[item-plan] texture differs: plan %d lookups %u/%u %u/%u, FindImage %d calls %u/%u %u/%u\n",
		             planned.count, planned.id[0].index, planned.id[0].generation, planned.id[1].index,
		             planned.id[1].generation, c.find_count, c.finds[0].index, c.finds[0].generation,
		             c.finds[1].index, c.finds[1].generation);
	}
}

// GPU thread: one stage's bindings prepared (the workload measure for [item-plan-ab]).
inline void NoteStage() {
	if (Blocks() != 0 && !Doubling()) Detail::AbS().stages++;
}
// v520: whether this frame runs the binding preparation twice.
inline bool DoubleNow() {
	return DoubleMode() && Blocks() != 0 &&
	       BlockOn(Common::FrameSkips::g_guest_flips.load(std::memory_order_relaxed));
}
// GPU thread, at each guest flip (after the flip count advanced): the frame that ended gets its cycles.
inline void AtFlip() {
	if (Blocks() == 0) return;
	auto&          a      = Detail::AbS();
	const uint64_t now    = ThreadCycles();
	const uint64_t flip   = Common::FrameSkips::g_guest_flips.load(std::memory_order_relaxed);
	const int      m      = flip != 0 && BlockOn(flip - 1) ? 1 : 0;
	const bool     border = flip != 0 && (flip - 1) % Blocks() == 0; // first frame of a block: skipped
	if (a.last_cycles != 0 && !border) {
		a.mode[m].frames++;
		a.mode[m].cycles += now - a.last_cycles;
		a.mode[m].stages += a.stages;
	}
	a.last_cycles = now;
	a.stages      = 0;
	const auto t  = std::chrono::steady_clock::now();
	if (t - a.last < std::chrono::seconds(10)) return;
	const auto line = [&](const char* name, const Detail::Ab& x) {
		const double f = static_cast<double>(std::max<uint64_t>(x.frames, 1));
		return std::make_tuple(name, static_cast<double>(x.frames), static_cast<double>(x.cycles) / f / 1e6,
		                       static_cast<double>(x.stages) / f,
		                       static_cast<double>(x.cycles) / static_cast<double>(std::max<uint64_t>(x.stages, 1)));
	};
	const auto [n0, f0, c0, s0, p0] = line("off", a.mode[0]);
	const auto [n1, f1, c1, s1, p1] = line("on", a.mode[1]);
	const double g0 = static_cast<double>(FrameAb::g_gpu_ns[0].exchange(0)) / 1e6 / std::max(f0, 1.0);
	const double g1 = static_cast<double>(FrameAb::g_gpu_ns[1].exchange(0)) / 1e6 / std::max(f1, 1.0);
	std::fprintf(stderr,
	             "[item-plan-ab] 10 s, blocks of %llu frames: off %.0f frames, %.2f Mcycles/frame, %.0f stages/frame, "
	             "%.0f cycles/stage, GPU %.2f ms/frame | on %.0f frames, %.2f Mcycles/frame, %.0f stages/frame, %.0f "
	             "cycles/stage, GPU %.2f ms/frame\n",
	             static_cast<unsigned long long>(Blocks()), f0, c0, s0, p0, g0, f1, c1, s1, p1, g1);
	(void)n0;
	(void)n1;
	a.mode[0] = a.mode[1] = {};
	a.last                = t;
}

// GPU thread, once per packet: report every 10 s.
inline void MaybeReport() {
	auto&      s   = Detail::S();
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last < std::chrono::seconds(10)) return;
	const double secs = std::chrono::duration<double>(now - s.last).count();
	const auto   take = [&](std::atomic<uint64_t>& v) { return static_cast<double>(v.exchange(0)) / secs; };
	const double planned = take(s.planned), not_plannable = take(s.not_plannable), owner = take(s.owner),
	             no_program = take(s.no_program), compared = take(s.compared), agree = take(s.agree),
	             used = take(s.plans_used), mismatch = take(s.plans_mismatch);
	const double tex_consumed = take(s.tex_consumed), tex_valid = take(s.tex_valid), tex_invalid = take(s.tex_invalid);
	const double consumed = take(s.consumed), consume_stale = take(s.consume_stale), consume_none = take(s.consume_none);
	const double b_planned = take(s.buf_planned), b_unknown = take(s.buf_unknown), b_compared = take(s.buf_compared),
	             b_agree = take(s.buf_agree);
	std::fprintf(stderr,
	             "[item-plan] %.1f s: textures planned %.0f/s, owner %.0f/s, not plannable %.0f/s | stages "
	             "without a published program %.0f/s | GPU thread: plans used %.0f/s (program mismatch %.0f/s), "
	             "textures compared %.0f/s, agree %.0f/s, differ total %llu\n",
	             secs, planned, owner, not_plannable, no_program, used, mismatch, compared, agree,
	             static_cast<unsigned long long>(s.differ.load()));
	std::fprintf(stderr,
	             "[item-plan] buffers planned %.0f/s, unknown (host zone) %.0f/s | GPU thread: compared %.0f/s, "
	             "agree %.0f/s, differ total %llu | FindBuffers from plans %.0f/s, plan stale %.0f/s, no plan %.0f/s | FindImage calls in planned bindings %.0f/s, plans valid %.0f/s, stale %.0f/s (not certifiable %.0f, page list %.0f, record %.0f /s)\n",
	             b_planned, b_unknown, b_compared, b_agree, static_cast<unsigned long long>(s.buf_differ.load()), consumed,
	             consume_stale, consume_none, tex_consumed, tex_valid, tex_invalid,
	             static_cast<double>(ImagePeek::g_invalid[0].exchange(0)) / secs,
	             static_cast<double>(ImagePeek::g_invalid[1].exchange(0)) / secs,
	             static_cast<double>(ImagePeek::g_invalid[2].exchange(0)) / secs);
	s.last = now;
}

} // namespace Libs::Graphics::ItemPlan

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_ITEMPLAN_H_ */
