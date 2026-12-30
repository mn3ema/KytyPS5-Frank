#pragma once
// w259: Wwise's int16 mixer (AK::AudioMgr) now and then gets a voice whose sample pointer is null although its state says
// "data ready" (seen 11-16, 12-03, 12-20 and 12-29, always the same instruction). It reads address 0 + the position and the
// game closes. Its source registers are pointed at silence instead: that voice's buffer (~10 ms) is silent, the rest goes on.
// KYTY_SILENT_VOICE=0: the crash, as before.
#include <cstdint>
#include <cstring>

namespace Loader::SilentVoice {

alignas(64) inline uint8_t g_silence[512u * 1024u] {}; // position + length: at most 2 x 65,535 samples of 2 bytes

// True when the registers were changed and the instruction can run again. pc must be readable, and 0x140 bytes before it.
inline bool Redirect(uint64_t pc, uint64_t& r9, uint64_t& rbx) {
	// w267: any unreadable pointer, not only null: the voice's source was freed and its memory used for something else
	// (12-29, x_heavy_zf.log: a garbage pointer). The caller has found that the read at this instruction failed.
	constexpr uint64_t   longest   = 0x20000; // 65,535 samples of 2 bytes
	static const uint8_t last[]    = {0x44, 0x0f, 0xb7, 0x4b, 0xfe}; // movzx r9d, word [rbx - 2]
	static const uint8_t head[]    = {0x4c, 0x03, 0x0f, 0x4c, 0x03, 0x16, 0x89, 0xc3, 0x41, 0x89, 0xc3}; // add r9,[rdi]; add r10,[rsi]; ...
	static const uint8_t block32[] = {0xc4, 0xc2, 0x7d, 0x23, 0x09};       // vpmovsxwd ymm1, [r9]
	static const uint8_t block8[]  = {0xc4, 0x82, 0x79, 0x23, 0x0c, 0x69}; // vpmovsxwd xmm1, [r9 + r13*2]
	static const uint8_t single[]  = {0x44, 0x0f, 0xbf, 0x1b};             // movsx r11d, word [rbx]
	const auto*          code      = reinterpret_cast<const uint8_t*>(pc);
	bool                 found     = false;
	for (uint32_t back = sizeof(head); back <= 0x140u && !found; back++) found = std::memcmp(code - back, head, sizeof(head)) == 0; // ('last' is 0x136 behind it)
	if (!found) return false;
	const uint64_t silence = reinterpret_cast<uint64_t>(g_silence);
	if (std::memcmp(code, single, sizeof(single)) == 0) { // (r9 is the count here)
		rbx = silence;
		return true;
	}
	if (std::memcmp(code, last, sizeof(last)) == 0) {
		rbx = silence + 2;
		return true;
	}
	if (std::memcmp(code, block32, sizeof(block32)) != 0 && std::memcmp(code, block8, sizeof(block8)) != 0) return false;
	const uint64_t length = rbx - r9; // to the end of the block loop
	if (length > longest) return false;
	r9  = silence;
	rbx = silence + length;
	return true;
}

// w265: the voice filter asks a source for its next decoded buffer (a ring of 3) after seeing that one is ready, and another
// thread resets the source in between: index -1, a read far outside (12-29, eboot+0x1dc8ca). True: the registers are set to
// go on where the caller goes when no buffer is ready ("no data yet"), as if it had looked a moment later.
// rip is the faulting instruction; rsp holds the saved rbx and the return address, 16 readable bytes.
inline bool NoBufferYet(uint64_t& rip, uint64_t& rsp, uint64_t& rbx, uint64_t r8, bool (*readable)(uint64_t, uint64_t)) {
	static const uint8_t code[] = {0x53, 0x44, 0x8b, 0x87, 0x24, 0x01, 0x00, 0x00, 0x48, 0x89, 0xd1, 0x8b, 0x56, 0x08, 0x4d, 0x89, 0xc1,
	                               0x0f, 0xb6, 0xda, 0x49, 0xc1, 0xe1, 0x04, 0x01, 0xdb, 0x4a, 0x8b, 0x84, 0x0f, 0x30, 0x01, 0x00, 0x00};
	constexpr uint64_t   before = 26; // the load of the ring slot
	if (r8 < 6u || r8 > 0xffffffffu || !readable( /* w267: a ring of 6, any other index */ rip - before, sizeof(code)) || std::memcmp(reinterpret_cast<const void*>(rip - before), code, sizeof(code)) != 0 ||
	    !readable(rsp, 16)) {
		return false;
	}
	uint64_t stack[2];
	std::memcpy(stack, reinterpret_cast<const void*>(rsp), sizeof(stack));
	static const uint8_t ready[] = {0x41, 0xbf, 0x2d, 0x00, 0x00, 0x00, 0xeb, 0x1a}; // mov r15d, data ready; jmp
	static const uint8_t none[]  = {0x41, 0xbf, 0x2e, 0x00, 0x00, 0x00};             // mov r15d, no data ready
	constexpr uint64_t   other   = 0x1c;
	if (!readable(stack[1], other + sizeof(none)) || std::memcmp(reinterpret_cast<const void*>(stack[1]), ready, sizeof(ready)) != 0 ||
	    std::memcmp(reinterpret_cast<const void*>(stack[1] + other), none, sizeof(none)) != 0) {
		return false;
	}
	rbx = stack[0];
	rsp += 16;
	rip = stack[1] + other;
	return true;
}

} // namespace Loader::SilentVoice
