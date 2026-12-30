#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_ADDRWATCH_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_ADDRWATCH_H_

// w67 (diagnostics): KYTY_ADDR_WATCH=<hex guest address>[,<address>...] with
// KYTY_ADDR_WATCH_TRIGGER=<file>. Once the file exists, every draw and dispatch of the next whole
// presented frame that binds an image whose guest address is listed prints one line:
// [addr-watch] f=<frame> n=<order> <kind> <shader hash> <r|W|T> img=<id> addr=<address> <w>x<h>
// The file is renamed to <file>.done; writing it again watches another frame.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace Libs::Graphics::AddrWatch {

struct State {
	std::vector<uint64_t> addresses;
	const char*           trigger   = nullptr;
	uint64_t              armed     = UINT64_MAX; // the frame being watched
	uint64_t              checked   = UINT64_MAX;
	uint32_t              order     = 0;
};

inline State& Get() {
	static State state = [] {
		State s;
		const char* list = std::getenv("KYTY_ADDR_WATCH");
		s.trigger        = std::getenv("KYTY_ADDR_WATCH_TRIGGER");
		while (list != nullptr && *list != 0) {
			char* end = nullptr;
			const uint64_t a = std::strtoull(list, &end, 16);
			if (a != 0) s.addresses.push_back(a);
			list = (end != nullptr && *end == ',') ? end + 1 : nullptr;
		}
		return s;
	}();
	return state;
}

inline bool Enabled() {
	const auto& s = Get();
	return s.trigger != nullptr && !s.addresses.empty();
}

// Called per command with the presented-frame count; true while the watched frame runs.
inline bool Active(uint64_t frame) {
	auto& s = Get();
	if (s.armed != UINT64_MAX) {
		if (frame == s.armed) return true;
		if (frame > s.armed) {
			std::fprintf(stderr, "[addr-watch] frame %llu done, %u commands\n",
			             static_cast<unsigned long long>(s.armed), s.order);
			s.armed = UINT64_MAX;
		}
		return false;
	}
	if (s.checked == frame) return false;
	s.checked = frame;
	std::error_code ec;
	if (!std::filesystem::exists(s.trigger, ec)) return false;
	std::filesystem::remove(std::string(s.trigger) + ".done", ec);
	std::filesystem::rename(s.trigger, std::string(s.trigger) + ".done", ec);
	s.armed = frame + 1;
	s.order = 0;
	std::fprintf(stderr, "[addr-watch] armed for frame %llu\n", static_cast<unsigned long long>(s.armed));
	return false;
}

inline uint32_t NextOrder() { return Get().order++; }

// w76: the guest queue whose submission is being processed (0 graphics, 1+ compute), and whether a
// frame is being watched (queue switches, waits and label writes are printed then too).
inline std::atomic<uint32_t>& Queue() {
	static std::atomic<uint32_t> queue {0};
	return queue;
}
inline bool Armed() { return Get().armed != UINT64_MAX; }

inline bool Watched(uint64_t address) {
	for (const auto a: Get().addresses) {
		if (a == address) return true;
	}
	return false;
}

} // namespace Libs::Graphics::AddrWatch

#endif
