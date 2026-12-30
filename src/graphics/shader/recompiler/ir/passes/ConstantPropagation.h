#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

void ConstantPropagationPass(const BlockList& blocks, uint32_t wave_size = 64);
struct Program;
uint32_t SimplifyBoundedLoopRegisters(Program& program);
uint32_t SimplifyLocalAddressStores(Program& program);
// w241, KYTY_LDS_LANE_SLOTS (0: off). A pixel or vertex shader has no workgroup: its LDS is storage of the
// invocation's own (a function array). The guest's compiler spills registers there, one dword a
// lane (ds_write_addtid_b32 / ds_read_addtid_b32: offset + lane * 4), so an invocation only ever
// touches its own lane's dwords, but the lane was part of the index and the driver kept the whole
// array (2,560 bytes in the fight's light shader 9fea8985090a55b2) in local memory. When every
// LDS access of the shader has that form, each offset becomes one dword at a fixed place.
// Returns the accesses changed; slots: how many dwords are left.
uint32_t PackLaneSlots(Program& program, uint32_t& slots);
// Reads of the current lane's bit of a wave mask that is known per lane (a ballot of a
// predicate, a constant, or bitwise logic of those) become that predicate. Returns how many.
uint32_t FoldLaneMasks(Program& program);

} // namespace Libs::Graphics::ShaderRecompiler::IR
