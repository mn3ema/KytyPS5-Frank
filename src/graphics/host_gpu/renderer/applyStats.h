#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYSTATS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYSTATS_H_

#include <array>
#include "common/cachedGetenv.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

// KYTY_APPLY_STATS=1 (v454, parallel apply step P0, diagnostics only; nothing changes otherwise):
// counters for the parallel ordered apply design (docs/parallel_apply_design_20261127.md). Per GPU
// thread, printed every 5 s:
// - [apply-state]: per draw/dispatch item (outermost CpuCost scope kind), which "state left by the
//   previous command" it consumed. These are what a segment cut must reset or re-establish.
// - [apply-ranges]: per submission, buffer ranges whose obtain found CPU-dirty bytes (an upload:
//   SynchronizeBuffer copies or the stream-buffer copy) more than once in the same submission,
//   i.e. the guest CPU rewrote them between two GPU uses in one submission.
// - [apply-scanner]: SRT refreshes taken from the draw-prep scanner or prepared in parallel versus
//   walked on the GPU thread, and where in the submission the walks fall (item index / items).
namespace Libs::Graphics::ApplyStats {

enum State : uint32_t {
	PipelineKept,   // compute: pipeline bind skipped, same pipeline as the previous dispatch (delta)
	DeltaPush,      // CommitBindings pushed only what differs from the previous push
	DeltaSlot,      // a buffer slot taken over from the previous dispatch's binding (v445b)
	MultiDrawReplay, // a multi-draw sub-draw replayed from the packet's base
	RenderingKept,  // BeginRendering returned early: the open rendering scope was kept
	SetReused,      // DescriptorHeap handed out a set of a finished tick (shared pool state)
	RunContinues,   // a compute dispatch continued the previous dispatch's run (no barrier)
	BindlessChecked, // CommitBindings skipped bindless images already checked at this generation
	StateCount
};

inline constexpr const char* StateNames[StateCount] = {"pipeline-kept", "delta-push", "delta-slot",
                                                       "multidraw-replay", "rendering-kept", "set-reused",
                                                       "run-continues", "bindless-checked"};

[[nodiscard]] inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_APPLY_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

namespace Detail {
struct ThreadStats {
	// Items and states.
	uint32_t                              depth      = 0;
	uint32_t                              item_mask  = 0;
	uint64_t                              items      = 0;
	uint64_t                              items_with = 0; // consumed at least one state
	std::array<uint64_t, StateCount>      notes {};       // every note
	std::array<uint64_t, StateCount>      items_by {};    // items that consumed the state
	std::array<uint64_t, 128>             items_kind {};
	// The current submission.
	bool                                  in_submission = false;
	uint32_t                              sub_items     = 0;
	std::unordered_map<uint64_t, uint32_t> sub_uploads; // (address ^ size * k) -> dirty obtains
	// [apply-rewrites] (v456): per range uploaded in this submission, the hash of the guest bytes at
	// the first upload and whether a later upload saw different bytes; and which path copied.
	struct Rewrite {
		uint64_t hash    = 0;
		uint32_t count   = 0;
		bool     changed = false;
		bool     stream  = false;
		bool     sync    = false;
	};
	std::unordered_map<uint64_t, Rewrite> sub_rewrites;
	std::vector<uint32_t>                 sub_misses;   // item index of each walked refresh
	// Totals since the last print.
	uint64_t                              submissions      = 0;
	uint64_t                              uploads          = 0;
	uint64_t                              upload_ranges    = 0; // distinct per submission
	uint64_t                              ranges_twice     = 0; // dirty at >= 2 obtains in one submission
	uint64_t                              uploads_repeated = 0; // the 2nd, 3rd... of those
	uint64_t                              rw_same_stream = 0, rw_same_sync = 0, rw_same_both = 0;
	uint64_t                              rw_changed_stream = 0, rw_changed_sync = 0, rw_changed_both = 0;
	uint64_t                              rw_repeat_same = 0, rw_repeat_changed = 0; // per repeat upload
	uint64_t                              scanner_hits     = 0;
	uint64_t                              scanner_walks    = 0;
	uint64_t                              walks_outside    = 0; // walked outside a submission/item
	std::array<uint64_t, 10>              miss_decile {};
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
inline thread_local ThreadStats* t_stats = nullptr;
inline ThreadStats&              Get() {
	if (t_stats == nullptr) {
		t_stats = new ThreadStats; // per thread, kept for the run
	}
	return *t_stats;
}

inline void Print(ThreadStats& s) {
	const auto items = s.items != 0 ? static_cast<double>(s.items) : 1.0;
	char       line[1024];
	int        n = std::snprintf(line, sizeof(line), "[apply-state] items %llu, with any state %.1f%% |",
	                             static_cast<unsigned long long>(s.items), 100.0 * static_cast<double>(s.items_with) / items);
	for (uint32_t i = 0; i < StateCount && n > 0 && n < static_cast<int>(sizeof(line)); i++) {
		n += std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), " %s %.1f%% (%llu)", StateNames[i],
		                   100.0 * static_cast<double>(s.items_by[i]) / items, static_cast<unsigned long long>(s.notes[i]));
	}
	std::fprintf(stderr, "%s\n", line);
	n = std::snprintf(line, sizeof(line), "[apply-state] items by kind:");
	for (uint32_t k = 0; k < 128 && n > 0 && n < static_cast<int>(sizeof(line)); k++) {
		if (s.items_kind[k] != 0) {
			n += std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), " %c %llu", static_cast<char>(k),
			                   static_cast<unsigned long long>(s.items_kind[k]));
		}
	}
	std::fprintf(stderr, "%s\n", line);
	std::fprintf(stderr,
	             "[apply-ranges] submissions %llu, dirty obtains (uploads) %llu over %llu ranges; ranges dirty at >= 2 "
	             "obtains in one submission %llu (%.2f%% of ranges), their repeated uploads %llu\n",
	             static_cast<unsigned long long>(s.submissions), static_cast<unsigned long long>(s.uploads),
	             static_cast<unsigned long long>(s.upload_ranges), static_cast<unsigned long long>(s.ranges_twice),
	             s.upload_ranges != 0 ? 100.0 * static_cast<double>(s.ranges_twice) / static_cast<double>(s.upload_ranges)
	                                  : 0.0,
	             static_cast<unsigned long long>(s.uploads_repeated));
	std::fprintf(stderr,
	             "[apply-rewrites] ranges uploaded >= 2 times in one submission: bytes unchanged %llu (stream %llu, "
	             "sync %llu, both %llu), bytes changed %llu (stream %llu, sync %llu, both %llu) | repeat uploads: same "
	             "bytes as the first %llu, different %llu\n",
	             static_cast<unsigned long long>(s.rw_same_stream + s.rw_same_sync + s.rw_same_both),
	             static_cast<unsigned long long>(s.rw_same_stream), static_cast<unsigned long long>(s.rw_same_sync),
	             static_cast<unsigned long long>(s.rw_same_both),
	             static_cast<unsigned long long>(s.rw_changed_stream + s.rw_changed_sync + s.rw_changed_both),
	             static_cast<unsigned long long>(s.rw_changed_stream), static_cast<unsigned long long>(s.rw_changed_sync),
	             static_cast<unsigned long long>(s.rw_changed_both), static_cast<unsigned long long>(s.rw_repeat_same),
	             static_cast<unsigned long long>(s.rw_repeat_changed));
	const auto walks = s.scanner_walks != 0 ? static_cast<double>(s.scanner_walks) : 1.0;
	n                = std::snprintf(line, sizeof(line),
	                                 "[apply-scanner] refreshes taken %llu, walked %llu (%.1f%%), walked outside an item %llu | walks "
	                                 "by position in the submission (tenths):",
	                                 static_cast<unsigned long long>(s.scanner_hits), static_cast<unsigned long long>(s.scanner_walks),
	                                 s.scanner_hits + s.scanner_walks != 0
	                                     ? 100.0 * static_cast<double>(s.scanner_walks) /
	                                           static_cast<double>(s.scanner_hits + s.scanner_walks)
	                                     : 0.0,
	                                 static_cast<unsigned long long>(s.walks_outside));
	for (uint32_t d = 0; d < 10 && n > 0 && n < static_cast<int>(sizeof(line)); d++) {
		n += std::snprintf(line + n, sizeof(line) - static_cast<size_t>(n), " %.0f%%",
		                   100.0 * static_cast<double>(s.miss_decile[d]) / walks);
	}
	std::fprintf(stderr, "%s\n", line);
	const auto depth = s.depth;
	const auto mask  = s.item_mask;
	s                = ThreadStats {};
	s.depth          = depth;
	s.item_mask      = mask;
	s.last           = std::chrono::steady_clock::now();
}
} // namespace Detail

// The outermost draw/dispatch scope on this thread begins / ends (CpuCost::Scope).
inline void ItemBegin(char kind) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth++ == 0) {
		s.item_mask = 0;
		s.items++;
		s.items_kind[static_cast<uint8_t>(kind) & 127u]++;
		if (s.in_submission) s.sub_items++;
	}
}
inline void ItemEnd() {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (s.depth == 0) return;
	if (--s.depth == 0 && s.item_mask != 0) {
		s.items_with++;
		for (uint32_t i = 0; i < StateCount; i++) {
			if ((s.item_mask & (1u << i)) != 0) s.items_by[i]++;
		}
	}
}
inline void Note(State state) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	s.notes[state]++;
	s.item_mask |= 1u << state;
}
namespace Detail {
// FNV-1a over 8-byte words; ranges over 64 KiB hash 16 blocks of 4 KiB spread over the range.
[[nodiscard]] inline uint64_t HashGuest(uint64_t address, uint64_t size) {
	uint64_t h       = 0xcbf29ce484222325ull ^ size;
	auto     mix     = [&](uint64_t from, uint64_t bytes) {
		const auto* p     = reinterpret_cast<const uint8_t*>(from);
		uint64_t    i     = 0;
		for (; i + 8 <= bytes; i += 8) {
			uint64_t w;
			std::memcpy(&w, p + i, 8);
			h = (h ^ w) * 0x100000001b3ull;
		}
		for (; i < bytes; i++) h = (h ^ p[i]) * 0x100000001b3ull;
	};
	if (size <= 65536u) {
		mix(address, size);
	} else {
		const uint64_t step = (size - 4096u) / 15u;
		for (uint64_t b = 0; b < 16u; b++) mix(address + b * step, 4096u);
	}
	return h;
}
} // namespace Detail

// A buffer range's obtain found CPU-dirty bytes and uploaded them (stream: the stream-buffer copy
// path, else a SynchronizeBuffer copy).
// `hash`: of the bytes the upload copied (0: hash the whole range here; only for paths that just
// read all of it, since a range can hold pages the tracker keeps unreadable).
inline void NoteUpload(uint64_t address, uint64_t size, bool stream = false, uint64_t hash_in = 0) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	s.uploads++;
	if (!s.in_submission) return;
	const auto key   = address ^ (size * 0x9e3779b97f4a7c15ull);
	auto&      count = s.sub_uploads[key];
	if (++count >= 2u) s.uploads_repeated++;
	const auto hash = hash_in != 0 ? hash_in : Detail::HashGuest(address, size);
	auto&      rw   = s.sub_rewrites[key];
	if (rw.count == 0) {
		rw.hash = hash;
	} else if (hash == rw.hash) {
		s.rw_repeat_same++;
	} else {
		s.rw_repeat_changed++;
		rw.changed = true;
		rw.hash    = hash;
	}
	rw.count++;
	(stream ? rw.stream : rw.sync) = true;
}
// An SRT refresh: taken from the scanner / parallel preparation, or walked here.
inline void NoteRefresh(bool walked) {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (!walked) {
		s.scanner_hits++;
		return;
	}
	s.scanner_walks++;
	if (s.in_submission && s.depth != 0) {
		s.sub_misses.push_back(s.sub_items != 0 ? s.sub_items - 1u : 0u);
	} else {
		s.walks_outside++;
	}
}
inline void SubmissionBegin() {
	if (!Enabled()) return;
	auto& s         = Detail::Get();
	s.in_submission = true;
	s.sub_items     = 0;
	s.sub_uploads.clear();
	s.sub_rewrites.clear();
	s.sub_misses.clear();
}
inline void SubmissionEnd() {
	if (!Enabled()) return;
	auto& s = Detail::Get();
	if (!s.in_submission) return;
	s.in_submission = false;
	s.submissions++;
	s.upload_ranges += s.sub_uploads.size();
	for (const auto& [key, count]: s.sub_uploads) {
		if (count >= 2u) s.ranges_twice++;
	}
	for (const auto& [key, rw]: s.sub_rewrites) {
		if (rw.count < 2u) continue;
		const int path = rw.stream && rw.sync ? 2 : (rw.stream ? 0 : 1);
		auto&     slot = rw.changed ? (path == 0 ? s.rw_changed_stream : path == 1 ? s.rw_changed_sync : s.rw_changed_both)
		                            : (path == 0 ? s.rw_same_stream : path == 1 ? s.rw_same_sync : s.rw_same_both);
		slot++;
	}
	s.sub_rewrites.clear();
	for (const auto index: s.sub_misses) {
		const auto decile = s.sub_items != 0 ? (static_cast<uint64_t>(index) * 10u) / s.sub_items : 0u;
		s.miss_decile[decile < 10u ? decile : 9u]++;
	}
	s.sub_uploads.clear();
	s.sub_misses.clear();
	if (std::chrono::steady_clock::now() - s.last >= std::chrono::seconds(5)) {
		Detail::Print(s);
	}
}

} // namespace Libs::Graphics::ApplyStats

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_APPLYSTATS_H_ */
