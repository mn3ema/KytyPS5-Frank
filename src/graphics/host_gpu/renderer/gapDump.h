#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GAPDUMP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GAPDUMP_H_

// v497 diagnostics (KYTY_GAP_DUMP=<hex hash>[,<hex hash>...]): what is recorded in the GPU gap after a
// listed timed command. GpuTiming measures a gap from the After of one timed guest draw/dispatch to the
// Before of the next; the long gaps (f29gapdb_f: ~520 us after eaa507075716aa3b, ~390 us after
// dec083415ec94cc6, ~205 us after 560f14e0c2595116) stay without dispatch barriers. From the After of a
// listed command to the next Before, every command closure recorded on this thread (its lambda type,
// which names the CommandRecorder method), every PM4 packet and every renderer item is noted; at the
// next After the list is printed with the key of the command that followed ([gap-dump]).
// KYTY_GAP_DUMP_AFTER: seconds of run time before dumping (default 200: the fight); 4 dumps per hash.
// Nothing changes otherwise.

#include <chrono>
#include "common/cachedGetenv.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::GapDump {

namespace Detail {
struct Config {
	std::vector<uint64_t> hashes;
	double                after_s = 200.0;
};
inline const Config& Get() {
	static const Config c = [] {
		Config r;
		if (const char* v = KYTY_ENV("KYTY_GAP_DUMP"); v != nullptr) {
			const std::string_view text(v);
			for (size_t b = 0; b < text.size();) {
				const auto e = std::min(text.find(',', b), text.size());
				if (e > b) r.hashes.push_back(std::strtoull(std::string(text.substr(b, e - b)).c_str(), nullptr, 16));
				b = e + 1;
			}
		}
		if (const char* v = KYTY_ENV("KYTY_GAP_DUMP_AFTER"); v != nullptr) r.after_s = std::strtod(v, nullptr);
		return r;
	}();
	return c;
}
struct State {
	bool                                   in_gap   = false; // between the listed After and the next Before
	bool                                   awaiting = false; // gap closed, waiting for the next After's key
	uint64_t                               from     = 0;
	std::vector<std::string>               notes;
	std::unordered_map<uint64_t, uint32_t> dumps;
};
inline State& St() {
	static thread_local State s;
	return s;
}
inline double Seconds() {
	static const auto start = std::chrono::steady_clock::now();
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace Detail

inline bool Enabled() {
	return !Detail::Get().hashes.empty();
}

// GpuTiming::Before: the next timed command starts.
inline void BeforeTimed() {
	if (!Enabled()) return;
	auto& s = Detail::St();
	if (s.in_gap) {
		s.in_gap   = false;
		s.awaiting = true;
	}
}

// GpuTiming::After of the timed command `key`.
inline void AfterTimed(uint64_t key) {
	if (!Enabled()) return;
	auto& s = Detail::St();
	if (s.awaiting) {
		s.awaiting = false;
		char head[160];
		std::snprintf(head, sizeof(head), "[gap-dump] after %016llx, next timed %016llx: %zu notes\n",
		              static_cast<unsigned long long>(s.from), static_cast<unsigned long long>(key), s.notes.size());
		std::string text = head;
		for (const auto& n: s.notes) {
			text += "[gap-dump]   ";
			text += n;
			text += '\n';
		}
		std::fputs(text.c_str(), stderr);
		std::fflush(stderr);
		s.notes.clear();
	}
	const auto& c = Detail::Get();
	bool        listed = false;
	for (const auto h: c.hashes) listed = listed || h == key;
	if (!listed || Detail::Seconds() < c.after_s) return;
	auto& n = s.dumps[key];
	if (n >= 4) return;
	n++;
	s.in_gap   = true;
	s.awaiting = false;
	s.from     = key;
	s.notes.clear();
}

inline void Note(const char* what) {
	if (!Enabled()) return;
	auto& s = Detail::St();
	if (!s.in_gap || s.notes.size() >= 400) return;
	std::string n(what);
	if (n.size() > 200) n.resize(200);
	s.notes.push_back(std::move(n));
}

inline void NotePacket(uint32_t opcode) {
	if (!Enabled() || !Detail::St().in_gap) return;
	char text[32];
	std::snprintf(text, sizeof(text), "pm4 opcode 0x%02x", opcode);
	Note(text);
}

inline void NoteItem(char kind) {
	if (!Enabled() || !Detail::St().in_gap) return;
	char text[32];
	std::snprintf(text, sizeof(text), "item kind %c", kind != 0 ? kind : '.');
	Note(text);
}

} // namespace Libs::Graphics::GapDump

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GAPDUMP_H_ */
