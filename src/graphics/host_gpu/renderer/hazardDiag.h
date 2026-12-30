#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HAZARDDIAG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HAZARDDIAG_H_

// v491/v492 diagnostics (KYTY_HAZARD_DIAG=1; reviewers 11-29, "shadow mode first"): how many
// barriers a hazard-driven scheme would need, against how many the renderer records. Nothing changes.
// v492: cheap enough to run at speed (v491's page sets ran the game at ~1 fps, which broke the timed
// menu inputs of the test route): epoch tables instead of sets.
// Per draw/dispatch item (CpuCost::Scope) on the command-processor thread:
//  - buffer reads: BufferCache::ObtainBuffer with is_written false; writes: MarkGpuWritten;
//  - images by slot: RebindImages (storage binding = write, else read); a draw's render targets
//    (render-target writes: consecutive draws writing the same target need no barrier);
//  - unbounded writes: a stage with raw address writes (has_address_writes).
// Simulation: each simulated barrier starts a new epoch; a 64 KB block / image slot holds the epoch
// of its last pending write and read. An item conflicts when it reads a block/image written in the
// current epoch, or writes one read or written in it (render-target after render-target excepted);
// then one barrier is counted before it and its own accesses start the new epoch. Blocks are
// direct-mapped without tags (a collision can only add a barrier). Ranges over 32 MB count as a
// whole-memory access. Not modelled: layout transitions, image aliases.
// [hazard-diag] every 10 s.

#include <algorithm>
#include "common/cachedGetenv.h"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace Libs::Graphics::HazardDiag {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_HAZARD_DIAG");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

namespace Detail {

inline constexpr uint32_t BlockShift = 16;
inline constexpr uint32_t Blocks     = 1u << 16u;
inline constexpr uint32_t Images     = 1u << 16u;
inline constexpr uint64_t MaxBlocks  = 512;

inline int KindIndex(char kind) {
	switch (kind) {
		case 'X':
		case 'I': return 0; // dispatch
		case 0: return 2;
		default: return 1; // draw
	}
}

struct Item {
	std::vector<std::pair<uint64_t, uint64_t>> reads, writes; // block ranges [first, last]
	std::vector<uint32_t>                      read_images, write_images, target_images;
	bool unbounded = false, all_read = false, all_write = false;
	void Clear() {
		reads.clear();
		writes.clear();
		read_images.clear();
		write_images.clear();
		target_images.clear();
		unbounded = all_read = all_write = false;
	}
};

struct State {
	uint32_t epoch = 1;
	std::array<uint32_t, Blocks> block_write {}, block_read {};
	std::array<uint32_t, Images> image_write {}, image_read {}, image_target {};
	uint32_t all_write_epoch = 0, all_read_epoch = 0, unbounded_epoch = 0;
	int      last_kind = 2;
	Item     item;
	int      depth = 0;
	char     kind  = 0;
	uint64_t w_items[2] {}, w_needed[3][3] {}, w_unbounded = 0, w_images = 0, w_buffers = 0, w_actual = 0;
	uint64_t w_target_skips = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline State& Get() {
	static thread_local State s;
	return s;
}
inline uint32_t Slot(uint64_t block) {
	return static_cast<uint32_t>((block * 0x9e3779b97f4a7c15ull) >> 48u) & (Blocks - 1u);
}

inline void AddRange(Item& item, bool write, uint64_t vaddr, uint64_t size) {
	if (size == 0) return;
	const uint64_t first = vaddr >> BlockShift, last = (vaddr + size - 1) >> BlockShift;
	if (last - first >= MaxBlocks) {
		(write ? item.all_write : item.all_read) = true;
		return;
	}
	(write ? item.writes : item.reads).emplace_back(first, last);
}

inline void Report(State& s) {
	const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.last).count();
	const auto   rate = [&](uint64_t v) { return static_cast<double>(v) / std::max(secs, 0.001); };
	uint64_t     needed = 0;
	for (auto& row: s.w_needed)
		for (auto v: row) needed += v;
	std::fprintf(stderr,
	             "[hazard-diag] %.1f s: items %.0f/s (dispatch %.0f, draw %.0f) | barriers recorded %.0f/s | "
	             "hazard-driven would need %.0f/s: before a dispatch after dispatch %.0f / after draw %.0f, "
	             "before a draw after dispatch %.0f / after draw %.0f, other %.0f | first conflict: buffers %.0f, "
	             "images %.0f, unbounded %.0f | render target after render target (no barrier) %.0f/s\n",
	             secs, rate(s.w_items[0] + s.w_items[1]), rate(s.w_items[0]), rate(s.w_items[1]), rate(s.w_actual),
	             rate(needed), rate(s.w_needed[0][0]), rate(s.w_needed[0][1]), rate(s.w_needed[1][0]),
	             rate(s.w_needed[1][1]),
	             rate(s.w_needed[0][2] + s.w_needed[1][2] + s.w_needed[2][0] + s.w_needed[2][1] + s.w_needed[2][2]),
	             rate(s.w_buffers), rate(s.w_images), rate(s.w_unbounded), rate(s.w_target_skips));
	for (auto& v: s.w_items) v = 0;
	for (auto& row: s.w_needed)
		for (auto& v: row) v = 0;
	s.w_unbounded = s.w_images = s.w_buffers = s.w_actual = s.w_target_skips = 0;
	s.last = std::chrono::steady_clock::now();
}

// 0 none, 1 buffers, 2 images, 3 unbounded.
inline int Conflict(State& s, const Item& it) {
	const uint32_t e = s.epoch;
	const bool any_buffer = !it.reads.empty() || !it.writes.empty() || it.all_read || it.all_write;
	if ((it.unbounded && (any_buffer || s.all_write_epoch == e)) || (s.unbounded_epoch == e && any_buffer)) return 3;
	if ((it.all_read || it.all_write) && s.all_write_epoch == e) return 1;
	if (it.all_write && s.all_read_epoch == e) return 1;
	for (const auto& [first, last]: it.reads) {
		if (s.all_write_epoch == e) return 1;
		for (uint64_t b = first; b <= last; b++) {
			if (s.block_write[Slot(b)] == e) return 1;
		}
	}
	for (const auto& [first, last]: it.writes) {
		if (s.all_write_epoch == e || s.all_read_epoch == e) return 1;
		for (uint64_t b = first; b <= last; b++) {
			const auto slot = Slot(b);
			if (s.block_write[slot] == e || s.block_read[slot] == e) return 1;
		}
	}
	if (it.all_read || it.all_write) {
		// A whole-memory access against any pending block write (or read, for a write): scanning
		// the table is too slow; counted as a conflict when anything was written this epoch.
		for (const auto v: s.block_write)
			if (v == e) return 1;
	}
	for (const auto img: it.read_images) {
		if (s.image_write[img] == e || s.image_target[img] == e) return 2;
	}
	for (const auto img: it.write_images) {
		if (s.image_write[img] == e || s.image_read[img] == e || s.image_target[img] == e) return 2;
	}
	for (const auto img: it.target_images) {
		if (s.image_write[img] == e || s.image_read[img] == e) return 2;
		if (s.image_target[img] == e) s.w_target_skips++;
	}
	return 0;
}

inline void Stamp(State& s, const Item& it) {
	const uint32_t e = s.epoch;
	for (const auto& [first, last]: it.reads)
		for (uint64_t b = first; b <= last; b++) s.block_read[Slot(b)] = e;
	for (const auto& [first, last]: it.writes)
		for (uint64_t b = first; b <= last; b++) s.block_write[Slot(b)] = e;
	if (it.all_read) s.all_read_epoch = e;
	if (it.all_write) s.all_write_epoch = e;
	if (it.unbounded) s.unbounded_epoch = e;
	for (const auto img: it.read_images) s.image_read[img] = e;
	for (const auto img: it.write_images) s.image_write[img] = e;
	for (const auto img: it.target_images) s.image_target[img] = e;
}

} // namespace Detail

inline void ItemBegin(char kind) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth++ != 0) return;
	s.kind = kind;
	s.item.Clear();
}

inline void ItemEnd() {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth == 0 || --s.depth != 0) return;
	const int k = Detail::KindIndex(s.kind);
	s.w_items[std::min(k, 1)]++;
	if (const int c = Detail::Conflict(s, s.item); c != 0) {
		s.w_needed[k][s.last_kind]++;
		(c == 1 ? s.w_buffers : c == 2 ? s.w_images : s.w_unbounded)++;
		s.epoch++;
	}
	Detail::Stamp(s, s.item);
	s.last_kind = k;
	if (std::chrono::steady_clock::now() - s.last >= std::chrono::seconds(10)) Detail::Report(s);
}

inline void NoteRead(uint64_t vaddr, uint64_t size) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth != 0) Detail::AddRange(s.item, false, vaddr, size);
}
inline void NoteWrite(uint64_t vaddr, uint64_t size) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth != 0) Detail::AddRange(s.item, true, vaddr, size);
}
// written: storage binding (a shader write); target: a draw's render target.
inline void NoteImage(uint32_t slot, bool written, bool target = false) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth == 0) return;
	slot &= Detail::Images - 1u;
	(target ? s.item.target_images : written ? s.item.write_images : s.item.read_images).push_back(slot);
}
inline void NoteUnbounded() {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth != 0) s.item.unbounded = true;
}
inline void NoteActualBarrier() {
	if (!Enabled()) return;
	Detail::Get().w_actual++;
}

} // namespace Libs::Graphics::HazardDiag

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HAZARDDIAG_H_ */
