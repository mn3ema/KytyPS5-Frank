#include "graphics/shader/recompiler/ir/RtHw.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "common/cachedGetenv.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"

#include "common/assert.h"

#include <algorithm>
#include <cstdlib>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {

// v440 callable split (IR/RtCallable.h): the two halves of a ray-tracing shader on Vulkan's
// ray-tracing pipeline. The guest compute dispatch becomes a trace of (threads x groups.x,
// groups.y, groups.z) invocations: 32 consecutive launch ids form one guest wave (subgroups in a
// ray-generation shader are 32 consecutive launch ids on the RTX 5090, rt_probe), the workgroup
// built-ins come from the launch id, and the guest register state crosses each call in the payload.

namespace {

uint32_t LaunchVariable(EmitterState& state, spv::BuiltIn builtin) {
	const auto vector  = state.builder.Type(spv::OpTypeVector, TypeU32(state), 3u);
	const auto pointer = TypePointer(state, spv::StorageClassInput, vector);
	const auto id      = state.builder.DefineGlobalVariable(pointer, spv::StorageClassInput);
	state.builder.AddAnnotation(spv::OpDecorate, id, spv::DecorationBuiltIn, builtin);
	state.interface_variables.push_back(id);
	return id;
}

uint32_t LaunchComponent(EmitterState& state, uint32_t variable, uint32_t component) {
	const auto pointer = state.builder.AllocateId();
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassInput, TypeU32(state)),
	                          pointer, variable, ConstantU32(state, component));
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
	return value;
}

uint32_t PayloadElement(EmitterState& state, uint32_t slot) {
	const auto storage = state.program.rt_role == IR::RtRole::Raygen ? spv::StorageClassCallableDataKHR
	                                                                 : spv::StorageClassIncomingCallableDataKHR;
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, storage, TypeU32(state)), pointer,
	                          state.rt_payload_variable, ConstantU32(state, slot));
	return pointer;
}

uint32_t PayloadNotedPage(EmitterState& state) {
	return PayloadElement(state, std::max(state.program.rt_payload_words, 1u));
}

} // namespace

// w162, KYTY_RT_NOOP=<n> (measurement): n calls that return at once before every material's call: what the call
// costs without the material's code. The noted page's word says which kind a call is.
uint32_t RtNoopCalls(const EmitterState& state) {
	static const uint32_t calls = [] {
		const char* value = KYTY_ENV("KYTY_RT_NOOP");
		return value != nullptr ? std::min(static_cast<uint32_t>(std::strtoul(value, nullptr, 0)), 16u) : 0u;
	}();
	return RtBranchlessLoads(state) && state.rt_fault_page_variable != 0 ? calls : 0u;
}

void EmitRtNoopReturn(EmitterState& state) {
	if (state.program.rt_role != IR::RtRole::Callable || RtNoopCalls(state) == 0) {
		return;
	}
	const auto word = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), word, PayloadNotedPage(state));
	const auto noop = Binary(state, spv::OpIEqual, TypeBool(state), word, ConstantU32(state, UINT32_MAX));
	const auto back = state.builder.AllocateId(), body = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, body, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, noop, back, body);
	EmitLabel(state, back);
	state.builder.AddFunction(spv::OpReturn);
	EmitLabel(state, body);
}

void EmitRtFaultPageToPayload(EmitterState& state) {
	state.builder.AddFunction(spv::OpStore, PayloadNotedPage(state), EmitRtNotedPage(state));
}

void DefineRtInterface(EmitterState& state) {
	state.builder.RequireCapability(spv::CapabilityRayTracingKHR);
	state.builder.RequireExtension("SPV_KHR_ray_tracing");
	// v441a: the guest's wave code after a callable call (cross-lane reads, the scalar state
	// broadcast) assumes its lanes run together again: structured merges reconverge.
	if (GetRtMaximalReconvergence()) {
		state.builder.RequireExtension("SPV_KHR_maximal_reconvergence");
		state.builder.AddExecutionMode(state.main_func, spv::ExecutionModeMaximallyReconvergesKHR);
	}
	const bool raygen  = state.program.rt_role == IR::RtRole::Raygen;
	const auto storage = raygen ? spv::StorageClassCallableDataKHR : spv::StorageClassIncomingCallableDataKHR;
	state.rt_payload_variable = state.builder.DefineGlobalVariable(
	    TypeU32ArrayPointer(state, storage, std::max(state.program.rt_payload_words, 1u) + 1u), storage); // (w107: + the noted page)
	if (raygen) {
		state.builder.AddAnnotation(spv::OpDecorate, state.rt_payload_variable, spv::DecorationLocation, 0u);
	}
	state.builder.AddName(state.rt_payload_variable, "guest_registers");
	state.rt_launch_id   = LaunchVariable(state, spv::BuiltInLaunchIdKHR);
	state.rt_launch_size = LaunchVariable(state, spv::BuiltInLaunchSizeKHR);
}

uint32_t RtPlaced(EmitterState& state, RtRecordSlot kind, uint32_t key, uint32_t value) {
	if (!state.rt_relocate) {
		return ConstantU32(state, value);
	}
	const auto [slot, added] = state.rt_record_slots.try_emplace(
	    std::pair {static_cast<uint32_t>(kind), key}, static_cast<uint32_t>(state.rt_record_words.size()));
	if (added) {
		state.rt_record_words.push_back(value);
	}
	EXIT_IF(state.rt_record_words.at(slot->second) != value);
	if (state.rt_record_variable == 0) {
		state.rt_record_variable = state.builder.AllocateId();
	}
	if (state.rt_record_at_entry) {
		state.rt_record_ids.resize(state.rt_record_words.size(), 0u);
		auto& id = state.rt_record_ids[slot->second];
		if (id == 0) {
			id = state.builder.AllocateId();
		}
		return id;
	}
	const auto pointer = state.builder.AllocateId();
	const auto loaded  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain,
	                          TypePointer(state, spv::StorageClassShaderRecordBufferKHR, TypeU32(state)), pointer,
	                          state.rt_record_variable, ConstantU32(state, 0u), ConstantU32(state, slot->second));
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), loaded, pointer);
	return loaded;
}

// w99: the RT device losses that read GPU address 0 all stopped at a shader-record load deep inside a
// callable (Aftermath, Dec 15 to 18), while the loads at its start never failed: the record's address
// is lost somewhere on the way. So the entry function reads each word once, at its start, and uses
// the value from there on. Volatile: the driver may not repeat the load further down.
void DefineRtRecordAtEntry(EmitterState& state, size_t offset) {
	state.rt_record_at_entry = false;
	const auto start = state.builder.FunctionWords();
	for (uint32_t slot = 0; slot < state.rt_record_ids.size(); slot++) {
		if (state.rt_record_ids[slot] == 0) {
			continue;
		}
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassShaderRecordBufferKHR, TypeU32(state)), pointer,
		                          state.rt_record_variable, ConstantU32(state, 0u), ConstantU32(state, slot));
		state.builder.AddFunction(spv::OpLoad, TypeU32(state), state.rt_record_ids[slot], pointer,
		                          spv::MemoryAccessVolatileMask);
	}
	state.builder.MoveFunctionTail(start, offset);
}

void DefineRtRecord(EmitterState& state) {
	if (state.rt_record_variable == 0) {
		return;
	}
	EXIT_IF(state.rt_record_words.empty() || state.rt_record_words.size() > IR::RtRecordMaxWords);
	const auto array = state.builder.DecoratedType(
	    spv::OpTypeArray, {{spv::OpDecorate, {spv::DecorationArrayStride, 4u}}}, TypeU32(state),
	    ConstantU32(state, static_cast<uint32_t>(state.rt_record_words.size())));
	// (the same struct type as another block of one such array would be; its decorations are the same)
	const auto block = state.builder.DecoratedType(spv::OpTypeStruct,
	                                               {{spv::OpMemberDecorate, {0, spv::DecorationOffset, 0}},
	                                                {spv::OpDecorate, {spv::DecorationBlock}}},
	                                               array);
	state.builder.DefineGlobalVariable(state.rt_record_variable,
	                                   TypePointer(state, spv::StorageClassShaderRecordBufferKHR, block),
	                                   spv::StorageClassShaderRecordBufferKHR);
	state.builder.AddName(state.rt_record_variable, "callable_record");
}

// v443e, a callable's loop cap (IR::RtCallableLoopLimit): void report(u32 decisions, u32 pc, u32
// entry_lanes: the subgroup's lanes when the callable started). On the
// decision that reaches the cap the invocation counts itself in the binding table's counters (their
// address is in the shader data, IR/RtCallable.h) and leaves what the host needs to name it: the
// callable's code hash, the guest pc of the loop decision, and how the wave looked there. Nothing
// here depends on the split the callable is in. Defined before the entry point (as get_bda_pointer).
void DefineRtLoopCapReport(EmitterState& state) {
	const auto u32 = TypeU32(state), u64 = TypeScalarU64(state), boolean = TypeBool(state);
	const auto function_type = state.builder.Type(spv::OpTypeFunction, TypeVoid(state), u32, u32, u32);
	state.rt_loop_cap_report_function = state.builder.AllocateId();
	const auto decisions = state.builder.AllocateId(), pc = state.builder.AllocateId();
	const auto entry_lanes = state.builder.AllocateId();
	const auto entry_label = state.builder.AllocateId(), report_label = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddName(state.rt_loop_cap_report_function, "callable_loop_cap_report");
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.rt_loop_cap_report_function,
	                          spv::FunctionControlMaskNone, function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, u32, decisions);
	state.builder.AddFunction(spv::OpFunctionParameter, u32, pc);
	state.builder.AddFunction(spv::OpFunctionParameter, u32, entry_lanes);
	EmitLabel(state, entry_label);
	const auto dword = state.program.bindings.dispatch_thread_dword;
	uint32_t   table = ConstantDeviceAddress(state, 0);
	if (dword != IR::PushData::NoStart) {
		table = Binary(state, spv::OpBitwiseOr, u64,
		               Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 3u)),
		               Binary(state, spv::OpShiftLeftLogical, u64,
		                      Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 4u)),
		                      state.builder.Constant(spv::OpConstant, u64, 32u, 0u)));
	}
	const auto fire = Binary(state, spv::OpLogicalAnd, boolean,
	                         Binary(state, spv::OpIEqual, boolean, decisions, ConstantU32(state, state.rt_loop_cap)),
	                         Binary(state, spv::OpINotEqual, boolean, table, ConstantDeviceAddress(state, 0)));
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, fire, report_label, merge_label);
	EmitLabel(state, report_label);
	const auto word = [&](uint32_t offset) {
		const auto address = Binary(state, spv::OpIAdd, u64, table,
		                            state.builder.Constant(spv::OpConstant, u64,
		                                                   IR::RtTargetSlots * IR::RtTargetWords * 4u + offset, 0u));
		return Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address);
	};
	const auto atomic = [&](spv::Op op, uint32_t pointer, uint32_t value) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(op, u32, result, pointer, ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u),
		                          value);
	};
	atomic(spv::OpAtomicExchange, word(32u),
	       ConstantU32(state, state.program.rt_role == IR::RtRole::Callable ? state.program.rt_code_hash
	                                                                        : static_cast<uint32_t>(state.program.shader_hash)));
	atomic(spv::OpAtomicExchange, word(36u), pc);
	if (IR::RtAddressTrapReport()) {
		// v443o: the lane and the wave only with KYTY_RT_TRAP_REPORT=1 (this function is inlined at
		// every loop decision of a callable; which callable and which decision is what names it).
		uint32_t lane = ConstantU32(state, UINT32_MAX);
		if (state.subgroup_local_invocation_id_variable != 0) {
			lane = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpLoad, u32, lane, state.subgroup_local_invocation_id_variable);
		}
		state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
		state.builder.RequireCapability(spv::CapabilityGroupNonUniformBallot);
		const auto ballot = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot,
		                          ConstantU32(state, spv::ScopeSubgroup), ConstantBool(state, true));
		const auto lanes = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, u32, lanes, ballot, 0);
		atomic(spv::OpAtomicExchange, word(40u), lane);
		atomic(spv::OpAtomicExchange, word(44u), lanes);
		atomic(spv::OpAtomicExchange, word(48u), LaunchComponent(state, state.rt_launch_id, 0));
		atomic(spv::OpAtomicExchange, word(52u), entry_lanes);
	}
	atomic(spv::OpAtomicIAdd, word(28u), ConstantU32(state, 1u));
	state.builder.AddFunction(spv::OpBranch, merge_label);
	EmitLabel(state, merge_label);
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

// v443l, the address trap for the addresses the host writes into a callable split's shader data
// (the launch extents, the binding table, the write bitmap): one that is in the first 16 KB after a
// 4 GiB boundary or is no dword's address is not dereferenced (IR/RtCallable.h; none of these
// buffers is there). True: usable. With the trap off, always.
uint32_t EmitRtAddressUsable(EmitterState& state, uint32_t address) {
	if (!IR::RtAddressTrap()) {
		return ConstantBool(state, true);
	}
	const auto u32 = TypeU32(state), boolean = TypeBool(state);
	const auto low = Unary(state, spv::OpUConvert, u32, address);
	return Binary(state, spv::OpLogicalAnd, boolean,
	              Binary(state, spv::OpUGreaterThanEqual, boolean, low, ConstantU32(state, IR::RtTrapPageBytes)),
	              Binary(state, spv::OpIEqual, boolean, Binary(state, spv::OpBitwiseAnd, u32, low, ConstantU32(state, 3u)),
	                     ConstantU32(state, 0u)));
}

// The trap's record in the binding table's counters (when the table's own address is usable):
// `site` 0 the guest address table (get_bda_pointer), 1 the launch extents, 3 the write bitmap.
void EmitRtAddressTrapped(EmitterState& state, uint32_t address, uint32_t site, uint32_t guest) {
	const auto dword = state.program.bindings.dispatch_thread_dword;
	if (dword == IR::PushData::NoStart) {
		return;
	}
	const auto u32 = TypeU32(state), u64 = TypeScalarU64(state);
	const auto table = Binary(state, spv::OpBitwiseOr, u64,
	                          Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 3u)),
	                          Binary(state, spv::OpShiftLeftLogical, u64,
	                                 Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 4u)),
	                                 state.builder.Constant(spv::OpConstant, u64, 32u, 0u)));
	EmitIfCondition(state, EmitRtAddressUsable(state, table), [&]() {
		const auto atomic = [&](spv::Op op, uint32_t word_offset, uint32_t value) {
			const auto at = Binary(state, spv::OpIAdd, u64, table,
			                       state.builder.Constant(spv::OpConstant, u64,
			                                              IR::RtTargetSlots * IR::RtTargetWords * 4u + word_offset, 0u));
			const auto pointer = Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), at);
			const auto result  = state.builder.AllocateId();
			state.builder.AddFunction(op, u32, result, pointer, ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u),
			                          value);
		};
		const auto high_of = [&](uint32_t value) {
			return Unary(state, spv::OpUConvert, u32,
			             Binary(state, spv::OpShiftRightLogical, u64, value,
			                    state.builder.Constant(spv::OpConstant, u64, 32u, 0u)));
		};
		atomic(spv::OpAtomicExchange, 80u, Unary(state, spv::OpUConvert, u32, address));
		atomic(spv::OpAtomicExchange, 84u, high_of(address));
		atomic(spv::OpAtomicExchange, 88u, guest != 0 ? Unary(state, spv::OpUConvert, u32, guest) : ConstantU32(state, 0u));
		atomic(spv::OpAtomicExchange, 92u, guest != 0 ? high_of(guest) : ConstantU32(state, 0u));
		atomic(spv::OpAtomicExchange, 96u,
		       ConstantU32(state, state.program.rt_role == IR::RtRole::Callable
		                              ? state.program.rt_code_hash
		                              : static_cast<uint32_t>(state.program.shader_hash)));
		atomic(spv::OpAtomicExchange, 100u, ConstantU32(state, site));
		atomic(spv::OpAtomicIAdd, 76u, ConstantU32(state, 1u));
	});
}

bool RtTracePc(const EmitterState& state) {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_RT_TRACE_PC");
		return value != nullptr && value[0] == '1';
	}();
	return enabled && state.program.rt_role == IR::RtRole::Callable && !state.program.dispatcher_fallback &&
	       state.program.bindings.dispatch_thread_dword != IR::PushData::NoStart;
}

void EmitRtTraceMark(EmitterState& state, RtTraceMark mark, uint32_t pc) {
	const auto u32 = TypeU32(state), u64 = TypeScalarU64(state);
	const auto dword = state.program.bindings.dispatch_thread_dword;
	const auto table = Binary(state, spv::OpBitwiseOr, u64,
	                          Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 3u)),
	                          Binary(state, spv::OpShiftLeftLogical, u64,
	                                 Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 4u)),
	                                 state.builder.Constant(spv::OpConstant, u64, 32u, 0u)));
	const auto atomic = [&](spv::Op op, uint32_t offset, uint32_t value) {
		const auto address = Binary(state, spv::OpIAdd, u64, table,
		                            state.builder.Constant(spv::OpConstant, u64,
		                                                   IR::RtTargetSlots * IR::RtTargetWords * 4u + offset, 0u));
		const auto pointer = Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address);
		const auto result  = state.builder.AllocateId();
		state.builder.AddFunction(op, u32, result, pointer, ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u),
		                          value);
	};
	switch (mark) {
		case RtTraceMark::Start: atomic(spv::OpAtomicIAdd, 56u, ConstantU32(state, 1u)); break;
		case RtTraceMark::End: atomic(spv::OpAtomicIAdd, 60u, ConstantU32(state, 1u)); break;
		case RtTraceMark::Block:
			atomic(spv::OpAtomicUMax, 64u, ConstantU32(state, pc));
			atomic(spv::OpAtomicExchange, 68u, ConstantU32(state, pc));
			atomic(spv::OpAtomicExchange, 72u, ConstantU32(state, state.program.rt_code_hash));
			break;
	}
}

uint32_t EmitRtWorkgroupInput(EmitterState& state, IR::StageInputKind kind, uint32_t component) {
	const auto* cs = state.input_info.compute;
	if (cs == nullptr) {
		return 0;
	}
	// The launch is (threads x groups, 1, 1): one-dimensional, so that 32 consecutive launch ids
	// share a subgroup (rt_probe: 2D launches pack 8x4 tiles). The group counts come from the
	// dispatch's thread extents in the shader data (BindingLayout: dispatch_thread_dword).
	const uint32_t t[3]    = {std::max(cs->threads_num[0], 1u), std::max(cs->threads_num[1], 1u),
	                          std::max(cs->threads_num[2], 1u)};
	const uint32_t threads = t[0] * t[1] * t[2];
	const auto u32 = [&](uint32_t value) { return ConstantU32(state, value); };
	const auto id  = [&]() { return LaunchComponent(state, state.rt_launch_id, 0); };
	const auto local_index = [&]() { return EmitBinaryU32(state, spv::OpUMod, id(), u32(threads)); };
	const auto count = [&](uint32_t axis) {
		// (at least 1: extents that were not read, the address trap, are 0, and these divide)
		return EmitGlsl<GLSLstd450UMax, IR::Type::U32>(
		    state, EmitBinaryU32(state, spv::OpUDiv, EmitDispatchThreadCount(state, axis), u32(t[axis])), u32(1u));
	};
	const auto group = [&](uint32_t axis) {
		const auto linear = EmitBinaryU32(state, spv::OpUDiv, id(), u32(threads));
		if (axis == 0u) {
			return EmitBinaryU32(state, spv::OpUMod, linear, count(0));
		}
		const auto above_x = EmitBinaryU32(state, spv::OpUDiv, linear, count(0));
		if (axis == 1u) {
			return EmitBinaryU32(state, spv::OpUMod, above_x, count(1));
		}
		return EmitBinaryU32(state, spv::OpUDiv, above_x, count(1));
	};
	const auto local = [&](uint32_t axis) {
		const uint32_t divisor = axis == 0u ? 1u : axis == 1u ? t[0] : t[0] * t[1];
		return EmitBinaryU32(state, spv::OpUMod, EmitBinaryU32(state, spv::OpUDiv, local_index(), u32(divisor)),
		                     u32(t[axis]));
	};
	switch (kind) {
		case IR::StageInputKind::LocalInvocationIndex: return local_index();
		case IR::StageInputKind::LocalInvocationId: return local(component);
		case IR::StageInputKind::WorkgroupId: return group(component);
		case IR::StageInputKind::NumWorkgroups: return count(component);
		case IR::StageInputKind::GlobalInvocationId:
			return EmitAddU32(state, EmitBinaryU32(state, spv::OpIMul, group(component), u32(t[component])),
			                  local(component));
		default: return 0;
	}
}

uint32_t EmitPayloadLoad(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.rt_payload_variable == 0 || !inst.Arg(0).IsImmediate()) {
		ctx.Fail(inst, "payload load outside a callable split");
	}
	const auto value = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, PayloadElement(state, inst.Arg(0).U32()));
	return value;
}

// w131: slot arg 1 of the wave-wide stack the guest keeps in VGPR arg 0.
static uint32_t RtStackSlot(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (!inst.Arg(0).IsImmediate()) {
		ctx.Fail(inst, "a wave stack without its register");
	}
	const auto reg      = inst.Arg(0).U32();
	uint32_t   variable = 0;
	for (const auto& [known, id]: state.rt_stack_variables) {
		if (known == reg) {
			variable = id;
		}
	}
	if (variable == 0) {
		variable = state.builder.DefineGlobalVariable(TypeU32ArrayPointer(state, spv::StorageClassPrivate, 32),
		                                              spv::StorageClassPrivate);
		state.builder.AddName(variable, "wave_stack");
		state.rt_stack_variables.emplace_back(reg, variable);
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, TypeU32(state)), pointer,
	                          variable, ctx.Arg(inst, 1));
	return pointer;
}

uint32_t EmitRtStackLoad(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto pointer = RtStackSlot(ctx, inst);
	const auto value   = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), value, pointer);
	return value;
}

void EmitRtStackStore(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto pointer = RtStackSlot(ctx, inst);
	ctx.state.builder.AddFunction(spv::OpStore, pointer, ctx.Arg(inst, 2));
}

void EmitPayloadStore(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.rt_payload_variable == 0 || !inst.Arg(0).IsImmediate()) {
		ctx.Fail(inst, "payload store outside a callable split");
	}
	state.builder.AddFunction(spv::OpStore, PayloadElement(state, inst.Arg(0).U32()), ctx.Arg(inst, 1));
}

bool RtTexTallyOn(const EmitterState& state) {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_RT_TEX_TALLY");
		return value != nullptr && value[0] == '1';
	}();
	return on && state.program.rt_role != IR::RtRole::None &&
	       state.program.bindings.dispatch_thread_dword != IR::PushData::NoStart;
}

void EmitRtTally(EmitterState& state, uint32_t word, uint32_t condition) {
	const auto dword = state.program.bindings.dispatch_thread_dword;
	const auto u32 = TypeU32(state), u64 = TypeScalarU64(state), boolean = TypeBool(state);
	const auto table = Binary(state, spv::OpBitwiseOr, u64,
	                          Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 3u)),
	                          Binary(state, spv::OpShiftLeftLogical, u64,
	                                 Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 4u)),
	                                 state.builder.Constant(spv::OpConstant, u64, 32u, 0u)));
	auto when = EmitRtAddressUsable(state, table);
	if (condition != 0u) {
		when = Binary(state, spv::OpLogicalAnd, boolean, when, condition);
	}
	EmitIfCondition(state, when, [&]() {
		const auto offset  = IR::RtTargetSlots * IR::RtTargetWords * 4u + (IR::RtProbeBase + word) * 4u;
		const auto pointer = Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state),
		                           Binary(state, spv::OpIAdd, u64, table, state.builder.Constant(spv::OpConstant, u64, offset, 0u)));
		state.builder.AddFunction(spv::OpAtomicIAdd, u32, state.builder.AllocateId(), pointer,
		                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u), ConstantU32(state, 1u));
	});
}

void EmitRtProbe(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto dword = state.program.bindings.dispatch_thread_dword;
	if (state.program.rt_role != IR::RtRole::Raygen || dword == IR::PushData::NoStart || !inst.Arg(0).IsImmediate()) {
		return;
	}
	const auto u32 = TypeU32(state), u64 = TypeScalarU64(state), boolean = TypeBool(state);
	const auto table = Binary(state, spv::OpBitwiseOr, u64,
	                          Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 3u)),
	                          Binary(state, spv::OpShiftLeftLogical, u64,
	                                 Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 4u)),
	                                 state.builder.Constant(spv::OpConstant, u64, 32u, 0u)));
	const auto bump = [&](uint32_t which) {
		const auto offset  = IR::RtTargetSlots * IR::RtTargetWords * 4u +
		                     (IR::RtProbeBase + inst.Arg(0).U32() * 4u + which) * 4u;
		const auto pointer = Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state),
		                           Binary(state, spv::OpIAdd, u64, table, state.builder.Constant(spv::OpConstant, u64, offset, 0u)));
		state.builder.AddFunction(spv::OpAtomicIAdd, u32, state.builder.AllocateId(), pointer,
		                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u), ConstantU32(state, 1u));
	};
	if (inst.Arg(0).U32() == IR::RtVisitProbeIndex) { // w122: one count at the pixel's word
		const auto packed = ctx.Arg(inst, 1);
		const auto x      = Binary(state, spv::OpBitwiseAnd, u32, packed, ConstantU32(state, 0xffffu));
		const auto y      = Binary(state, spv::OpBitwiseAnd, u32,
		                           Binary(state, spv::OpShiftRightLogical, u32, packed, ConstantU32(state, 16u)),
		                           ConstantU32(state, 0x7fffu));
		const auto inside = Binary(state, spv::OpLogicalAnd, boolean,
		                           Binary(state, spv::OpULessThan, boolean, x, ConstantU32(state, IR::RtVisitWidth)),
		                           Binary(state, spv::OpULessThan, boolean, y, ConstantU32(state, IR::RtVisitHeight)));
		const auto cell   = Binary(state, spv::OpIAdd, u32, Binary(state, spv::OpIMul, u32, y, ConstantU32(state, IR::RtVisitWidth)), x);
		const auto slot   = Select(state, u32, inside, cell, ConstantU32(state, IR::RtVisitWords - 1u));
		const auto bytes  = Binary(state, spv::OpIAdd, u32,
		                           Binary(state, spv::OpShiftLeftLogical, u32, slot, ConstantU32(state, 2u)),
		                           ConstantU32(state, IR::RtTargetSlots * IR::RtTargetWords * 4u + IR::RtVisitBase * 4u));
		const auto active = Binary(state, spv::OpLogicalAnd, boolean, ctx.Arg(inst, 2), EmitRtAddressUsable(state, table));
		EmitIfCondition(state, active, [&]() {
			const auto pointer = Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state),
			                           Binary(state, spv::OpIAdd, u64, table, Unary(state, spv::OpUConvert, u64, bytes)));
			state.builder.AddFunction(spv::OpAtomicIAdd, u32, state.builder.AllocateId(), pointer,
			                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u), ConstantU32(state, 1u));
		});
		return;
	}
	const auto magnitude = Binary(state, spv::OpBitwiseAnd, u32, ctx.Arg(inst, 1), ConstantU32(state, 0x7fffffffu));
	const auto zero      = Binary(state, spv::OpIEqual, boolean, magnitude, ConstantU32(state, 0u));
	const auto nan       = Binary(state, spv::OpUGreaterThan, boolean, magnitude, ConstantU32(state, 0x7f800000u));
	const auto active    = Binary(state, spv::OpLogicalAnd, boolean, ctx.Arg(inst, 2), EmitRtAddressUsable(state, table));
	// w131, KYTY_RT_PROBE_LANES=1: instead of zero / NaN values, the lanes whose place in the subgroup is not
	// the guest's (launch id mod 32), and the lanes whose subgroup is not whole.
	static const bool lanes_probe = [] {
		const char* value = KYTY_ENV("KYTY_RT_PROBE_LANES");
		return value != nullptr && value[0] == '1';
	}();
	if (lanes_probe && state.subgroup_local_invocation_id_variable != 0) {
		state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
		state.builder.RequireCapability(spv::CapabilityGroupNonUniformBallot);
		const auto lane  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32, lane, state.subgroup_local_invocation_id_variable);
		const auto guest = Binary(state, spv::OpBitwiseAnd, u32, LaunchComponent(state, state.rt_launch_id, 0),
		                          ConstantU32(state, 31u));
		const auto moved = Binary(state, spv::OpINotEqual, boolean, lane, guest);
		const auto ballot = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot,
		                          ConstantU32(state, spv::ScopeSubgroup), ConstantBool(state, true));
		const auto low = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, u32, low, ballot, 0);
		const auto part = Binary(state, spv::OpINotEqual, boolean, low, ConstantU32(state, UINT32_MAX));
		EmitIfCondition(state, active, [&]() { bump(0u); });
		EmitIfCondition(state, Binary(state, spv::OpLogicalAnd, boolean, active, moved), [&]() { bump(1u); });
		EmitIfCondition(state, Binary(state, spv::OpLogicalAnd, boolean, active, part), [&]() { bump(2u); });
		return;
	}
	EmitIfCondition(state, active, [&]() { bump(0u); });
	EmitIfCondition(state, Binary(state, spv::OpLogicalAnd, boolean, active, zero), [&]() { bump(1u); });
	EmitIfCondition(state, Binary(state, spv::OpLogicalAnd, boolean, active, nan), [&]() { bump(2u); });
}

void EmitExecuteCallable(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.program.rt_role != IR::RtRole::Raygen || state.rt_payload_variable == 0) {
		ctx.Fail(inst, "callable call outside a ray-generation shader");
	}
	const auto index = ctx.Arg(inst, 0);
	// Only lanes the guest has active, and only for an address in the target set.
	auto       call = Binary(state, spv::OpLogicalAnd, TypeBool(state), ctx.Arg(inst, 1),
	                               Binary(state, spv::OpINotEqual, TypeBool(state), index, ConstantU32(state, UINT32_MAX)));
	// w101 (KYTY_RT_CALL_LIMIT): past the limit this lane calls nothing more, and its wave leaves the
	// loops around the call as for a missing target. Reported through the loop cap's counters, with
	// 0xca11 as the pc.
	if (state.rt_call_count_variable != 0) {
		const auto u32_type = TypeU32(state);
		const auto before   = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32_type, before, state.rt_call_count_variable);
		const auto calls = Binary(state, spv::OpIAdd, u32_type, before, ConstantU32(state, 1u));
		state.builder.AddFunction(spv::OpStore, state.rt_call_count_variable, calls);
		const auto limit = ConstantU32(state, state.rt_call_limit);
		if (state.rt_loop_cap_report_function != 0) {
			const auto first     = Binary(state, spv::OpIEqual, TypeBool(state), calls, limit);
			const auto decisions = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpSelect, u32_type, decisions, first, ConstantU32(state, state.rt_loop_cap),
			                          ConstantU32(state, 0u));
			state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
			                          state.rt_loop_cap_report_function, decisions, ConstantU32(state, 0xca11u),
			                          ConstantU32(state, 0u));
		}
		const auto over = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), calls, limit);
		if (state.rt_missing_call_variable != 0) {
			EmitIfCondition(state, over, [&]() {
				state.builder.AddFunction(spv::OpStore, state.rt_missing_call_variable, ConstantU32(state, 1u));
			});
		}
		call = Binary(state, spv::OpLogicalAnd, TypeBool(state), call,
		              Unary(state, spv::OpLogicalNot, TypeBool(state), over));
	}
	// KYTY_RT_NO_CALLS=1 (diagnostics): the calls are left out.
	static const bool no_calls = [] {
		const char* value = KYTY_ENV("KYTY_RT_NO_CALLS");
		return value != nullptr && value[0] == '1';
	}();
	// KYTY_RT_COUNT=1 (diagnostics): per lane at the call site, three counters after the target
	// table (IR/RtCallable.h): +0 lanes active at the call, +4 of them with an address outside the
	// target set, +8 lanes that call. The host prints them ([rt-count]).
	static const bool count = [] {
		const char* value = KYTY_ENV("KYTY_RT_COUNT");
		return value != nullptr && value[0] == '1';
	}();
	const bool counting = count && state.program.bindings.dispatch_thread_dword != IR::PushData::NoStart;
	const auto u32 = TypeU32(state), u64 = TypeScalarU64(state), boolean = TypeBool(state);
	uint32_t   table = 0, table_ok = 0;
	// An atomic add to the counter word at `offset` + 4 * `index` (index 0: none).
	const auto bump = [&](uint32_t offset, uint32_t index_id = 0u, uint32_t by = 1u) {
		auto address = Binary(state, spv::OpIAdd, u64, table,
		                      state.builder.Constant(spv::OpConstant, u64,
		                                             IR::RtTargetSlots * IR::RtTargetWords * 4u + offset, 0u));
		if (index_id != 0u) {
			address = Binary(state, spv::OpIAdd, u64, address,
			                 Unary(state, spv::OpUConvert, u64,
			                       Binary(state, spv::OpShiftLeftLogical, u32, index_id, ConstantU32(state, 2u))));
		}
		const auto pointer = Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address);
		const auto result  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAtomicIAdd, u32, result, pointer, ConstantU32(state, 1u),
		                          ConstantU32(state, 0u), ConstantU32(state, by));
	};
	if (counting) {
		const auto dword = state.program.bindings.dispatch_thread_dword;
		table = Binary(state, spv::OpBitwiseOr, u64,
		               Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 3u)),
		               Binary(state, spv::OpShiftLeftLogical, u64,
		                      Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 4u)),
		                      state.builder.Constant(spv::OpConstant, u64, 32u, 0u)));
		table_ok           = EmitRtAddressUsable(state, table);
		const auto active  = Binary(state, spv::OpLogicalAnd, boolean, ctx.Arg(inst, 1), table_ok);
		const auto unknown = Binary(state, spv::OpLogicalAnd, boolean, active,
		                            Binary(state, spv::OpIEqual, boolean, index, ConstantU32(state, UINT32_MAX)));
		EmitIfCondition(state, active, [&]() { bump(0u); });
		EmitIfCondition(state, unknown, [&]() { bump(4u); });
		EmitIfCondition(state, Binary(state, spv::OpLogicalAnd, boolean, call, table_ok), [&]() { bump(8u); });
	}
	// w167, KYTY_RT_MIX=1 (with KYTY_RT_COUNT=1; measurement): how mixed the materials of a group of lanes are.
	// +108 groups with a call, +112 different callables in them ([rt-mix]). A group runs one callable after the
	// other, so callables per group is what sorting the rays by material could save.
	static const bool mix = [] {
		const char* value = KYTY_ENV("KYTY_RT_MIX");
		return value != nullptr && value[0] == '1';
	}();
	if (counting && mix) {
		state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
		state.builder.RequireCapability(spv::CapabilityGroupNonUniformBallot);
		state.builder.RequireCapability(spv::CapabilityGroupNonUniformShuffle);
		const auto scope  = ConstantU32(state, spv::ScopeSubgroup);
		const auto ballot = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot, scope, call);
		const auto lanes = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, u32, lanes, ballot, 0);
		const auto lane  = EmitSubgroupLocalInvocationId(state);
		uint32_t   lower = ConstantBool(state, false), same = ConstantBool(state, false);
		for (uint32_t k = 0; k < 32u; k++) {
			const auto other = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformShuffle, u32, other, scope, index, ConstantU32(state, k));
			const auto calls_too = Binary(state, spv::OpINotEqual, boolean,
			                              Binary(state, spv::OpBitwiseAnd, u32, lanes, ConstantU32(state, 1u << k)), ConstantU32(state, 0u));
			const auto before = Binary(state, spv::OpLogicalAnd, boolean, calls_too,
			                           Binary(state, spv::OpULessThan, boolean, ConstantU32(state, k), lane));
			lower = Binary(state, spv::OpLogicalOr, boolean, lower, before);
			same  = Binary(state, spv::OpLogicalOr, boolean, same,
			               Binary(state, spv::OpLogicalAnd, boolean, before, Binary(state, spv::OpIEqual, boolean, other, index)));
		}
		const auto counted = Binary(state, spv::OpLogicalAnd, boolean, call, table_ok);
		EmitIfCondition(state, Binary(state, spv::OpLogicalAnd, boolean, counted, Unary(state, spv::OpLogicalNot, boolean, lower)),
		                [&]() { bump(108u); });
		EmitIfCondition(state, Binary(state, spv::OpLogicalAnd, boolean, counted, Unary(state, spv::OpLogicalNot, boolean, same)),
		                [&]() { bump(112u); });
	}
	if (no_calls) {
		return;
	}
	// w150, KYTY_RT_SER: every lane calls its own material in one turn (w142), so neighbouring lanes run
	// different callables one after the other. The host regroups the lanes by callable first.
	// 1: all lanes at the call site; 2: only the lanes that call. Unset or 0: no regrouping.
	static const int ser = [] {
		const char* value = KYTY_ENV("KYTY_RT_SER");
		return value != nullptr && value[0] >= '0' && value[0] <= '2' ? value[0] - '0' : 0;
	}();
	const auto regroup = [&](uint32_t key) {
		state.builder.RequireCapability(spv::CapabilityShaderInvocationReorderNV);
		state.builder.RequireExtension("SPV_NV_shader_invocation_reorder");
		state.builder.AddFunction(spv::OpReorderThreadWithHintNV, key, ConstantU32(state, 10u));
	};
	if (ser == 1) {
		const auto next = Binary(state, spv::OpBitwiseAnd, u32, Binary(state, spv::OpIAdd, u32, index, ConstantU32(state, 1u)),
		                         ConstantU32(state, 1023u));
		regroup(Select(state, u32, call, next, ConstantU32(state, 0u)));
	}
	EmitIfCondition(state, call, [&]() {
		if (ser == 2) {
			regroup(Binary(state, spv::OpBitwiseAnd, u32, index, ConstantU32(state, 1023u)));
		}
		// v443c: the lanes inside each callable (in on the way in, out on the way back) and the
		// lanes back from their call, so a trace that never ends shows which callable holds them.
		if (counting) {
			EmitIfCondition(state, table_ok, [&]() { bump(IR::RtCounterWords * 4u, index); });
		}
		const bool noted = RtBranchlessLoads(state) && state.rt_fault_page_variable != 0;
		for (uint32_t extra = 0; extra < RtNoopCalls(state); extra++) { // w162
			state.builder.AddFunction(spv::OpStore, PayloadNotedPage(state), ConstantU32(state, UINT32_MAX));
			state.builder.AddFunction(spv::OpExecuteCallableKHR, index, state.rt_payload_variable);
		}
		if (noted) {
			state.builder.AddFunction(spv::OpStore, PayloadNotedPage(state), ConstantU32(state, 0u));
		}
		state.builder.AddFunction(spv::OpExecuteCallableKHR, index, state.rt_payload_variable);
		if (noted) {
			const auto page = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpLoad, TypeU32(state), page, PayloadNotedPage(state));
			EmitRtRecordNotedPage(state, page);
			if (counting) { // w117
				EmitIfCondition(state,
				                Binary(state, spv::OpLogicalAnd, boolean, table_ok,
				                       Binary(state, spv::OpINotEqual, boolean, page, ConstantU32(state, 0u))),
				                [&]() { bump(IR::RtMatNoted * 4u, index); });
			}
		}
		if (counting) {
			EmitIfCondition(state, table_ok, [&]() {
				bump(IR::RtCounterWords * 4u, index, UINT32_MAX);
				bump(24u);
				bump(IR::RtMatCalls * 4u, index);
			});
			const auto word = [&](uint32_t vgpr) {
				const auto value = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpLoad, u32, value, PayloadElement(state, IR::PayloadVgprSlot + vgpr));
				return value;
			};
			const auto empty = Binary(state, spv::OpIEqual, boolean,
			                          word(17u), ConstantU32(state, 0u));
			EmitIfCondition(state, Binary(state, spv::OpLogicalAnd, boolean, empty, table_ok),
			                [&]() { bump(IR::RtMatEmpty * 4u, index); });
		}
	});
	// v443: a lane whose call target the pipeline does not have notes it, and its wave then leaves
	// every loop at the loop's next exit decision (EmitStructuredTerminator) and runs to its end. The
	// target is missing while a generation with it is being built (the first one of a session, or an
	// older one that runs meanwhile). Such a lane used to go on as if the call had returned, with
	// nothing of what the callee does to its state, inside the guest's loops around the call.
	if (state.rt_missing_call_variable != 0 && state.rt_leave_on_missing_call) {
		const auto missing = Binary(state, spv::OpLogicalAnd, TypeBool(state), ctx.Arg(inst, 1),
		                            Binary(state, spv::OpIEqual, TypeBool(state), index, ConstantU32(state, UINT32_MAX)));
		EmitIfCondition(state, missing, [&]() {
			state.builder.AddFunction(spv::OpStore, state.rt_missing_call_variable, ConstantU32(state, 1u));
		});
	}
}


// w31 hardware RT (ir/RtHw.h): the walk as one ray query. All geometry is opaque in the host's BLAS,
// so one proceed finds the closest hit. Results go to a private array RtHwResult reads.
void EmitRtHwTrace(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&          state = ctx.state;
	const uint64_t tlas  = IR::RtHwTlasAddress().load();
	const uint64_t meta  = IR::RtHwMetaAddress().load();
	if (tlas == 0 || meta == 0) {
		ctx.Fail(inst, "hardware RT before its acceleration structure exists");
	}
	auto& b = state.builder;
	b.RequireCapability(spv::CapabilityRayQueryKHR);
	b.RequireExtension("SPV_KHR_ray_query");
	if (state.rt_hw_query == 0) {
		const auto query_type = b.Type(spv::OpTypeRayQueryKHR);
		state.rt_hw_query     = b.DefineGlobalVariable(TypePointer(state, spv::StorageClassPrivate, query_type),
		                                               spv::StorageClassPrivate);
		state.rt_hw_results =
		    b.DefineGlobalVariable(TypeU32ArrayPointer(state, spv::StorageClassPrivate, 8), spv::StorageClassPrivate);
		b.AddName(state.rt_hw_query, "rt_hw_query");
		b.AddName(state.rt_hw_results, "rt_hw_results");
	}
	const auto f32 = TypeF32(state), u32 = TypeU32(state), u64 = TypeScalarU64(state), boolean = TypeBool(state);
	const auto arg = [&](uint32_t i) { return Unary(state, spv::OpBitcast, f32, ctx.Arg(inst, i)); };
	const auto vec3 = TypeF32Vector(state, 3);
	const auto origin = b.AllocateId();
	b.AddFunction(spv::OpCompositeConstruct, vec3, origin, arg(0), arg(1), arg(2));
	const auto direction = b.AllocateId();
	b.AddFunction(spv::OpCompositeConstruct, vec3, direction, arg(3), arg(4), arg(5));
	const auto as = b.AllocateId();
	b.AddFunction(spv::OpConvertUToAccelerationStructureKHR, b.Type(spv::OpTypeAccelerationStructureKHR), as,
	              ConstantDeviceAddress(state, tlas));
	b.AddFunction(spv::OpRayQueryInitializeKHR, state.rt_hw_query, as, ConstantU32(state, 1u /* OpaqueKHR */),
	              ConstantU32(state, 0xffu), origin, ConstantF32Value(state, 0.0f), direction, arg(6));
	const auto proceed = b.AllocateId();
	b.AddFunction(spv::OpRayQueryProceedKHR, boolean, proceed, state.rt_hw_query);
	const auto committed = ConstantU32(state, 1u);
	const auto kind      = b.AllocateId();
	b.AddFunction(spv::OpRayQueryGetIntersectionTypeKHR, u32, kind, state.rt_hw_query, committed);
	// w42 test knob KYTY_RT_HW_MISS=1: every ray misses (the material callables never run).
	static const bool all_miss = [] {
		const char* v = std::getenv("KYTY_RT_HW_MISS");
		return v != nullptr && v[0] == '1';
	}();
	const auto hit = all_miss ? Binary(state, spv::OpINotEqual, boolean, kind, kind)
	                          : Binary(state, spv::OpINotEqual, boolean, kind, ConstantU32(state, 0u));
	const auto t   = b.AllocateId();
	b.AddFunction(spv::OpRayQueryGetIntersectionTKHR, f32, t, state.rt_hw_query, committed);
	const auto bary = b.AllocateId();
	b.AddFunction(spv::OpRayQueryGetIntersectionBarycentricsKHR, TypeF32Vector(state, 2), bary, state.rt_hw_query,
	              committed);
	const auto prim = b.AllocateId();
	b.AddFunction(spv::OpRayQueryGetIntersectionPrimitiveIndexKHR, u32, prim, state.rt_hw_query, committed);
	const auto custom_raw = b.AllocateId();
	b.AddFunction(spv::OpRayQueryGetIntersectionInstanceCustomIndexKHR, u32, custom_raw, state.rt_hw_query, committed);
	const auto sbt_raw = b.AllocateId();
	b.AddFunction(spv::OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR, u32, sbt_raw,
	              state.rt_hw_query, committed);
	const auto zero   = ConstantU32(state, 0u);
	const auto index  = Select(state, u32, hit, prim, zero);
	const auto custom = Select(state, u32, hit, custom_raw, zero);
	const auto sbt    = Select(state, u32, hit, sbt_raw, zero);
	const auto wide   = [&](uint32_t value) { return Unary(state, spv::OpUConvert, u64, value); };
	const auto load_at = [&](uint32_t address) {
		const auto pointer = b.AllocateId();
		b.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, address);
		const auto value = b.AllocateId();
		b.AddFunction(spv::OpLoad, u32, value, pointer, spv::MemoryAccessAlignedMask, 4u);
		return value;
	};
	// v2: the instance = the game's instance table (work words 8..9) + slot x 128.
	const uint64_t work      = IR::RtHwWorkAddress().load();
	const uint64_t meta_base = IR::RtHwMetaBaseAddress().load();
	if (work == 0 || meta_base == 0) {
		ctx.Fail(inst, "hardware RT v2 before its buffers exist");
	}
	// w43: counters for the builder's report (work words 12: traces, 13: hits; zeroed each frame).
	{
		const auto count_at = [&](uint64_t address, uint32_t value) {
			const auto pointer = b.AllocateId();
			b.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
			              ConstantDeviceAddress(state, address));
			const auto old = b.AllocateId();
			b.AddFunction(spv::OpAtomicIAdd, u32, old, pointer, ConstantU32(state, 1u /* Device */),
			              ConstantU32(state, 0u), value);
		};
		count_at(work + 48u, ConstantU32(state, 1u));
		count_at(work + 52u, Select(state, u32, hit, ConstantU32(state, 1u), ConstantU32(state, 0u)));
	}
	const auto table_lo = load_at(ConstantDeviceAddress(state, work + 32u));
	const auto table_hi = load_at(ConstantDeviceAddress(state, work + 36u));
	const auto table    = Binary(state, spv::OpBitwiseOr, u64, wide(table_lo),
	                             Binary(state, spv::OpShiftLeftLogical, u64, wide(table_hi), ConstantDeviceAddress(state, 32u)));
	const auto instance = Binary(state, spv::OpIAdd, u64, table,
	                             Binary(state, spv::OpIMul, u64, wide(custom), ConstantDeviceAddress(state, 128u)));
	const auto instance_lo = Unary(state, spv::OpUConvert, u32, instance);
	const auto instance_hi =
	    Unary(state, spv::OpUConvert, u32, Binary(state, spv::OpShiftRightLogical, u64, instance, ConstantDeviceAddress(state, 32u)));
	const auto base = load_at(Binary(state, spv::OpIAdd, u64, ConstantDeviceAddress(state, meta_base),
	                                 Binary(state, spv::OpIMul, u64, wide(sbt), ConstantDeviceAddress(state, 4u))));
	const auto record = Binary(state, spv::OpIAdd, u64, ConstantDeviceAddress(state, meta),
	                           Binary(state, spv::OpIMul, u64, wide(Binary(state, spv::OpIAdd, u32, base, index)),
	                                  ConstantDeviceAddress(state, 8u)));
	const auto load = [&](uint32_t dword) {
		return load_at(Binary(state, spv::OpIAdd, u64, record, ConstantDeviceAddress(state, dword * 4u)));
	};
	const auto extract = [&](uint32_t composite, uint32_t i) {
		const auto value = b.AllocateId();
		b.AddFunction(spv::OpCompositeExtract, f32, value, composite, i);
		return Unary(state, spv::OpBitcast, u32, value);
	};
	const uint32_t values[7] = {Select(state, u32, hit, load(1), ConstantU32(state, 0xffffffffu)),
	                            instance_lo,
	                            instance_hi,
	                            load(0),
	                            Unary(state, spv::OpBitcast, u32, t),
	                            extract(bary, 0),
	                            extract(bary, 1)};
	for (uint32_t i = 0; i < 7; i++) {
		const auto pointer = b.AllocateId();
		b.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, u32), pointer,
		              state.rt_hw_results, ConstantU32(state, i));
		b.AddFunction(spv::OpStore, pointer, values[i]);
	}
}

uint32_t EmitRtHwResult(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.rt_hw_results == 0 || !inst.Arg(0).IsImmediate()) {
		ctx.Fail(inst, "hardware RT result without its trace");
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, spv::StorageClassPrivate, TypeU32(state)),
	                          pointer, state.rt_hw_results, ConstantU32(state, inst.Arg(0).U32()));
	const auto value = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
	return value;
}

uint32_t EmitRtCallableIndex(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.program.rt_role != IR::RtRole::Raygen ||
	    state.program.bindings.dispatch_thread_dword == IR::PushData::NoStart) {
		ctx.Fail(inst, "callable index outside a ray-generation shader");
	}
	const auto u32 = TypeU32(state), u64 = TypeScalarU64(state), boolean = TypeBool(state);
	const auto c   = [&](uint32_t value) { return ConstantU32(state, value); };
	const auto low = ctx.Arg(inst, 0), high = ctx.Arg(inst, 1);
	const auto dword = state.program.bindings.dispatch_thread_dword;
	const auto table = Binary(state, spv::OpBitwiseOr, u64,
	                          Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 3u)),
	                          Binary(state, spv::OpShiftLeftLogical, u64,
	                                 Unary(state, spv::OpUConvert, u64, EmitShaderDataDwordLoad(state, dword + 4u)),
	                                 state.builder.Constant(spv::OpConstant, u64, 32u, 0u)));
	const auto word = [&](uint32_t slot, uint32_t index) {
		const auto offset  = Binary(state, spv::OpIAdd, u32, Binary(state, spv::OpIMul, u32, slot, c(IR::RtTargetWords * 4u)),
		                            c(index * 4u));
		const auto address = Binary(state, spv::OpIAdd, u64, table, Unary(state, spv::OpUConvert, u64, offset));
		const auto pointer = Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address);
		const auto value   = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32, value, pointer, spv::MemoryAccessAlignedMask, 4u);
		return value;
	};
	// RtTargetHash, in SPIR-V.
	auto h = Binary(state, spv::OpBitwiseXor, u32, Binary(state, spv::OpShiftRightLogical, u32, low, c(2u)),
	                Binary(state, spv::OpIMul, u32, high, c(0x9e3779b1u)));
	h = Binary(state, spv::OpBitwiseXor, u32, h, Binary(state, spv::OpShiftRightLogical, u32, h, c(15u)));
	h = Binary(state, spv::OpIMul, u32, h, c(0x85ebca6bu));
	h = Binary(state, spv::OpBitwiseXor, u32, h, Binary(state, spv::OpShiftRightLogical, u32, h, c(13u)));
	// v443l: a table address that is none (EmitRtAddressUsable) finds no target: no call.
	return EmitValueOrDefaultIfCondition(state, EmitRtAddressUsable(state, table), u32, c(UINT32_MAX), [&]() {
		uint32_t result = c(UINT32_MAX);
		for (uint32_t probe = 0; probe < IR::RtTargetProbes; probe++) {
			const auto slot  = Binary(state, spv::OpBitwiseAnd, u32, Binary(state, spv::OpIAdd, u32, h, c(probe)),
			                          c(IR::RtTargetSlots - 1u));
			const auto match = Binary(state, spv::OpLogicalAnd, boolean,
			                          Binary(state, spv::OpIEqual, boolean, word(slot, 0u), low),
			                          Binary(state, spv::OpIEqual, boolean, word(slot, 1u), high));
			const auto next = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpSelect, u32, next, match, word(slot, 2u), result);
			result = next;
		}
		return result;
	});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
