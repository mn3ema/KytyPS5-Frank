#ifndef EMULATOR_SRC_GRAPHICS_SHADER_RECOMPILER_IR_RTHW_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_RECOMPILER_IR_RTHW_H_

#include <atomic>
#include <cstdint>
#include <cstdlib>

// w31 hardware RT (docs/hw_rt_plan.md, KYTY_RT_HW=1): in the RT reflection shader's ray-generation
// module, the game's software BVH walk (0x10f4 .. 0x2310) is replaced by one ray query against the
// acceleration structure the host builds from the game's own (renderer/rtHwAccel.cpp), and the
// registers the code after 0x2310 reads are written from the hit.
namespace Libs::Graphics::ShaderRecompiler::IR {

constexpr uint64_t RtHwShader   = 0xe6d76d24f59f8015ull;
constexpr uint32_t RtHwTracePc  = 0x10f4; // the walk's first instruction (v_readlane_b32 s11, v143, 12)
constexpr uint32_t RtHwResumePc = 0x2310; // where the walk's result is read (s_mov_b32 s9, exec_lo)

[[nodiscard]] inline bool RtHwEnabled() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_RT_HW");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

// Set by the host builder once its buffers exist (before the shader is translated): the TLAS's
// device address and the per-triangle records' (uvec4: instance address low, high, triangle node
// pointer, leaf flags|primitive).
[[nodiscard]] inline std::atomic<uint64_t>& RtHwTlasAddress() {
	static std::atomic<uint64_t> value {0};
	return value;
}
[[nodiscard]] inline std::atomic<uint64_t>& RtHwMetaAddress() {
	static std::atomic<uint64_t> value {0};
	return value;
}
// v2: the metas are uvec2 (triangle node pointer, leaf flags|primitive), each BLAS's at its own base
// (a uint per BLAS id, the instance's SBT offset field); the instance address is the game's instance
// table (the builder's work area, uvec2 at word 8) + the instance's custom index (its slot) x 128.
[[nodiscard]] inline std::atomic<uint64_t>& RtHwMetaBaseAddress() {
	static std::atomic<uint64_t> value {0};
	return value;
}
[[nodiscard]] inline std::atomic<uint64_t>& RtHwWorkAddress() {
	static std::atomic<uint64_t> value {0};
	return value;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif // EMULATOR_SRC_GRAPHICS_SHADER_RECOMPILER_IR_RTHW_H_
