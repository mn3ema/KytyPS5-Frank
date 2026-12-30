#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERFUNCTIONS_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERFUNCTIONS_H_

#include "graphics/shader/recompiler/ir/RtCallable.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Decoder {

using ShaderCodeReader = std::function<bool(uint64_t, std::span<uint32_t>)>;

// The s_trap code the expansion emits for a call target outside the captured set. Guest
// s_trap instructions are no-ops, as on retail hardware; only this code reports a trap.
constexpr uint32_t ShaderCallMissTrapCode = 0x7fu;

// Expands scalar calls through immutable pointers or bounded scalar-buffer tables.
// Table calls retain runtime selection and trap on targets outside the captured set.
// Empty output means no calls; unresolved calls never discard guest instructions.
// consulted_user_data, when given, receives the user-data registers the result depends on;
// together with the code and the memory read through `read`, they determine the result.
bool InlineShaderFunctions(std::span<const uint32_t> code, uint64_t base,
                           std::span<const uint32_t> user_data, const ShaderCodeReader& read,
                           std::vector<uint32_t>& expanded, std::string& reason,
                           uint32_t wave_size = 64,
                           std::vector<uint32_t>* consulted_user_data = nullptr);

// v440 (ray-tracing shaders on callable shaders): a shader with one call site whose targets come
// from a table, split instead of inlined. main_code is the shader with the call replaced by s_nop
// (the translator emits the callable call at call_pc); each target's code has its returns
// (s_setpc_b64 of the return pair) replaced by s_endpgm. A target's callable index is its position.
struct ShaderCallSplit {
	struct Target {
		uint64_t   address = 0;
		IR::RtCode code; // w216: shared
	};
	uint32_t              call_pc    = 0; // byte offset of the call in main_code
	uint32_t              source_reg = 0; // SGPR pair with the target address
	uint32_t              return_reg = 0; // SGPR pair the call writes the return address to
	std::vector<uint32_t> main_code;
	std::vector<Target>   targets;
	// v442c: targets left out because their code could not be read as a callable function (calls
	// to them call nothing); the first one's reason.
	uint32_t              skipped_targets = 0;
	std::string           skipped_reason;
	// w57: each target's code as read (before its returns became s_endpgm), parallel to targets: a
	// later split with this one as `previous` reads that many words and compares, instead of
	// decoding the function again.
	using RawCode = IR::RtCode; // w216: the words themselves
	std::vector<RawCode>  raw;
	// w164: the targets left out, with the words their decoding read. While those words read the same, a later
	// split leaves them out again without decoding: with ~95 of them (code the game has not loaded, found or
	// not from start to start) every refresh took 40 ms on the GPU thread, two a second, in half the runs.
	struct BadTarget {
		uint64_t    address = 0;
		RawCode     raw;
		std::string reason;
	};
	std::vector<BadTarget> bad;
};
// previous (w57): an earlier split of the same shader: a target at the same address whose code
// reads the same is taken from it without decoding (~60 ms for e6d76d24's 236 targets otherwise).
// w217: what the thread's last split spent its time on (us), and on how much.
struct SplitTimes {
	double   analysis = 0, resolve = 0, table_read = 0, known_read = 0, decode = 0;
	uint32_t resolve_reads = 0, table_words = 0, known = 0, known_changed = 0, bad = 0, bad_changed = 0, kept = 0 /* w218 */, decoded = 0, decoded_bad = 0;
	uint64_t known_words = 0;
	double   worst_read = 0;
	uint64_t worst_address = 0;
	uint32_t worst_words = 0;
};
SplitTimes& LastSplitTimes();
bool SplitShaderCalls(std::span<const uint32_t> code, uint64_t base,
                      std::span<const uint32_t> user_data, const ShaderCodeReader& read,
                      uint32_t wave_size, ShaderCallSplit& split, std::string& reason,
                      const ShaderCallSplit* previous = nullptr);

// InlineShaderFunctions for a caller that expands the same shaders over and over (the pipeline
// cache, once per dispatch). The decoded shader is kept while its code is unchanged, and an
// expansion while the call targets resolve to the same addresses and the callee code reads the
// same; only the target resolution runs every time. The results equal InlineShaderFunctions'.
class ShaderFunctionExpander {
public:
	ShaderFunctionExpander();
	~ShaderFunctionExpander();
	ShaderFunctionExpander(const ShaderFunctionExpander&)            = delete;
	ShaderFunctionExpander& operator=(const ShaderFunctionExpander&) = delete;

	// code_hash, when nonzero, is the code's content hash (the program cache's shader hash): a
	// shader decoded with the same hash and size is taken as unchanged without comparing its code.
	bool Expand(std::span<const uint32_t> code, uint64_t base, std::span<const uint32_t> user_data,
	            const ShaderCodeReader& read, std::vector<uint32_t>& expanded, std::string& reason,
	            uint32_t wave_size, uint64_t code_hash = 0);
	// Whether the code Expand last analyzed at this address contains calls (true when unknown).
	[[nodiscard]] bool HasCalls(std::span<const uint32_t> code) const;
	// The user-data registers the last complete call resolution of this code (same content hash
	// and wave size) consulted, or nullptr when unknown. The resolution is a function of the
	// code, the base, the wave size, the memory it reads and the values of the registers it
	// consults: with those equal, another resolution consults the same registers and gives the
	// same result whatever the other registers hold.
	[[nodiscard]] const std::vector<uint32_t>* ConsultedUserData(std::span<const uint32_t> code,
	                                                             uint64_t code_hash,
	                                                             uint32_t wave_size) const;

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

// w25/w26 (KYTY_RT_BLOCK_CRASHERS): a callable (by IR::RtCodeHash of its code) the driver crashed compiling.
[[nodiscard]] bool RtCallableBlocked(uint32_t code_hash);
// w188: left out for this session (it does not translate); a shader's split was refused (taken once).
void               RtBlockCallable(uint32_t code_hash);
void               RtNoteRefused(uint64_t shader_hash);
[[nodiscard]] bool RtTakeRefused(uint64_t shader_hash);
// w189: the last merged generation of this shader is near the limits of one shader (buffers, images).
void               RtNoteCrowded(uint64_t shader_hash, bool crowded);
[[nodiscard]] bool RtIsCrowded(uint64_t shader_hash);
// w138: the driver crashed compiling it twice: compiled without the driver's optimizer. Blocked only after
// four strikes (two of them without it).
[[nodiscard]] bool RtCallableUnoptimized(uint32_t code_hash);

} // namespace Libs::Graphics::ShaderRecompiler::Decoder

#endif
