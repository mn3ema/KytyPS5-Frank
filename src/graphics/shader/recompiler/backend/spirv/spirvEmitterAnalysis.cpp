#include "common/assert.h"
#include "common/cachedGetenv.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include <cstdlib>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {

uint32_t PixelParameterLocation(const EmitterState& state, uint32_t attr) {
	std::array<uint32_t, 32> active_inputs {};
	uint32_t                 active_count = 0;
	for (const auto& input: state.inputs) {
		if (input.kind == IR::StageInputKind::Parameter) {
			active_inputs[active_count++] = input.location;
		}
	}
	return state.program.stage == ShaderType::Pixel
	           ? ShaderPixelParameterLocation(*state.input_info.pixel,
	                                          {active_inputs.data(), active_count}, attr)
	           : attr;
}

bool PixelParameterIsFlat(const EmitterState& state, uint32_t attr) {
	return state.program.stage == ShaderType::Pixel &&
	       ShaderPixelParameterIsFlat(*state.input_info.pixel, attr);
}

bool PixelParameterIsCustom(const EmitterState& state, uint32_t attr) {
	return state.program.stage == ShaderType::Pixel &&
	       ShaderPixelParameterIsCustom(*state.input_info.pixel, attr);
}

uint32_t OutputVariableForExport(const EmitterState& state, const IR::ExportInfo& exp) {
	if (exp.kind == IR::ExportTargetKind::Position && exp.index == 0) {
		return state.per_vertex_variable;
	}
	if (exp.kind == IR::ExportTargetKind::MrtZ) {
		return state.depth_variable;
	}
	for (const auto& binding: state.outputs) {
		const auto expected_kind = exp.kind == IR::ExportTargetKind::Mrt
		                               ? IR::StageOutputKind::Mrt
		                               : IR::StageOutputKind::Parameter;
		if (binding.kind == expected_kind && binding.index == exp.index) {
			return binding.variable_id;
		}
	}
	return 0;
}

uint32_t          ConstantU32(EmitterState& state, uint32_t value);
[[noreturn]] void ExitDescriptorBindingFailure(const EmitterState&       state,
                                               IR::DescriptorBindingKind kind, uint32_t resource,
                                               const char* reason) {
	EXIT("shader binding resolution failed during SPIR-V emit: hash=0x%016" PRIx64
	     " stage=%u resource=%" PRIu32 " binding_kind=%u reason=%s\n",
	     state.program.shader_hash, static_cast<unsigned>(state.program.stage), resource,
	     static_cast<unsigned>(kind), reason);
	std::abort();
}

uint32_t ResourceForDescriptor(const EmitterState& state, IR::DescriptorBindingKind kind,
                               uint32_t resource) {
	const auto* descriptor = IR::FindBinding(state.program.bindings, kind);
	if (descriptor == nullptr) {
		ExitDescriptorBindingFailure(state, kind, resource, "descriptor group was not allocated");
	}
	const auto found =
	    std::find(descriptor->resources.begin(), descriptor->resources.end(), resource);
	if (found == descriptor->resources.end()) {
		ExitDescriptorBindingFailure(state, kind, resource,
		                             "resource is absent from descriptor group");
	}
	return static_cast<uint32_t>(found - descriptor->resources.begin());
}

uint32_t DescriptorElementPointer(EmitterState& state, uint32_t result_ptr_type,
                                  uint32_t variable_id, uint32_t array_index,
                                  IR::DescriptorBindingKind kind, uint32_t resource,
                                  const char* variable_name) {
	if (variable_id == 0) {
		ExitDescriptorBindingFailure(state, kind, resource, variable_name);
	}
	// w93: a shared callable reads its sampler and image indices from its shader record; one past
	// the host set's capacity reads a descriptor that is not there (the RT device losses: a sampler
	// load at GPU address 0 in a callable, after a generation with more call targets went live). The
	// index is kept inside the fixed set's capacity. KYTY_RT_INDEX_CLAMP=0: as before.
	// w98, KYTY_RT_SAMPLE_PROBE=sampler (a test): in a callable every sampler is the set's first.
	if (kind == IR::DescriptorBindingKind::Samplers && state.program.rt_role == IR::RtRole::Callable &&
	    RtSampleProbe() == 2u) {
		array_index = ConstantU32(state, 0u);
	}
	static const bool clamp_index = [] {
		const char* value = KYTY_ENV("KYTY_RT_INDEX_CLAMP");
		return value == nullptr || value[0] != '0';
	}();
	if (clamp_index && state.rt_relocate && state.program.bindings.rt_fixed) {
		const auto* binding  = IR::FindBinding(state.program.bindings, kind);
		const auto  count    = binding != nullptr ? static_cast<uint32_t>(binding->resources.size()) : 0u;
		const auto  capacity = IR::RtFixedDescriptorCount(kind, count);
		if (capacity != 0u) {
			array_index = EmitGlsl<GLSLstd450UMin, IR::Type::U32>(state, array_index, ConstantU32(state, capacity - 1u));
		}
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, result_ptr_type, pointer, variable_id,
	                          array_index);
	if (RtRecordNonUniform(state)) {
		const bool storage = kind != IR::DescriptorBindingKind::Samplers &&
		                     ImageResourceAt(state, resource).resource_class == IR::ImageResourceClass::Storage;
		MarkRtNonUniform(state, pointer,
		                 storage ? spv::CapabilityStorageImageArrayNonUniformIndexing
		                         : spv::CapabilitySampledImageArrayNonUniformIndexing);
	}
	return pointer;
}

bool RtRecordNonUniform(const EmitterState& state) {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_RT_NONUNIFORM");
		return value == nullptr || value[0] != '0';
	}();
	return enabled && (state.rt_relocate || RtRaygenAlone(state));
}

void MarkRtNonUniform(EmitterState& state, uint32_t id, spv::Capability array_capability) {
	if (!RtRecordNonUniform(state)) {
		return;
	}
	state.builder.RequireExtension("SPV_EXT_descriptor_indexing");
	state.builder.RequireCapability(spv::CapabilityShaderNonUniform);
	state.builder.RequireCapability(array_capability);
	state.builder.AddAnnotation(spv::OpDecorate, id, spv::DecorationNonUniform);
}

const ImageDimensionInfo& ImageDimensionInfoFor(ImageDimension dimension) {
	for (const auto& info: ImageDimensions) {
		if (info.dimension == dimension) {
			return info;
		}
	}
	EXIT("SPIR-V image dimension %u is invalid\n", static_cast<uint32_t>(dimension));
	std::abort();
}

uint32_t ImageScalarType(EmitterState& state, Prospero::TextureNumericClass numeric_class) {
	switch (numeric_class) {
		case Prospero::TextureNumericClass::Float: return TypeF32(state);
		case Prospero::TextureNumericClass::Uint: return TypeU32(state);
		case Prospero::TextureNumericClass::Sint: return TypeI32(state);
		case Prospero::TextureNumericClass::Unsupported: break;
	}
	EXIT("invalid image numeric class");
}

uint32_t ImageVectorType(EmitterState& state, Prospero::TextureNumericClass numeric_class,
                         uint32_t components) {
	return state.builder.Type(spv::OpTypeVector, ImageScalarType(state, numeric_class), components);
}

bool BindlessAs2D(const IR::ImageResource& image) {
	return image.bindless && image.dimension == ImageDimension::Dim1D;
}

uint32_t ImageType(EmitterState& state, const IR::ImageResource& image) {
	uint32_t sampled = 0;
	uint32_t format  = spv::ImageFormatUnknown;
	if (image.resource_class == IR::ImageResourceClass::Sampled) {
		EXIT_IF(image.atomic);
		sampled = 1;
	} else if (image.resource_class == IR::ImageResourceClass::Storage) {
		EXIT_IF(image.numeric_class == Prospero::TextureNumericClass::Sint ||
		        image.numeric_class == Prospero::TextureNumericClass::Unsupported);
		sampled = 2;
		if (image.atomic) {
			EXIT_IF(image.numeric_class != Prospero::TextureNumericClass::Uint);
			format = image.atomic64 ? spv::ImageFormatR64ui : spv::ImageFormatR32ui;
			if (image.atomic64) {
				state.builder.RequireExtension("SPV_EXT_shader_image_int64");
				state.builder.RequireCapability(spv::CapabilityInt64);
				state.builder.RequireCapability(spv::CapabilityInt64Atomics);
				state.builder.RequireCapability(spv::CapabilityInt64ImageEXT);
			}
		}
	} else {
		EXIT("invalid image resource class");
	}
	const auto& info = ImageDimensionInfoFor(BindlessAs2D(image) ? ImageDimension::Dim2D : image.dimension);
	const auto scalar_type = image.atomic64 ? TypeScalarU64(state)
	                                        : ImageScalarType(state, image.numeric_class);
	return state.builder.Type(spv::OpTypeImage, scalar_type,
	                          info.spirv_dimension, image.depth_compare ? 1u : 0u, info.arrayed,
	                          info.multisampled, sampled, format);
}

uint32_t ImageViewSizeType(EmitterState& state, ImageDimension dimension) {
	switch (ImageDimensionInfoFor(dimension).coordinate_components) {
		case 1u: return TypeU32(state);
		case 2u: return TypeU32Vector(state, 2);
		case 3u: return TypeU32Vector(state, 3);
		default: return 0;
	}
}

uint32_t LoadImageDescriptor(EmitterState& state, uint32_t resource, uint32_t mip,
                             uint32_t array_index) {
	const auto& image_resource = ImageResourceAt(state, resource);
	if (image_resource.bindless) {
		EXIT_IF(image_resource.resource_class == IR::ImageResourceClass::Storage &&
		        (image_resource.atomic || image_resource.dimension != ImageDimension::Dim2D));
		const auto type     = ImageType(state, image_resource);
		EXIT_IF(state.bindless_slot == 0 || (!state.program.bindings.rt_fixed &&
		                                     !state.bindless_image_variables.contains(type)));
		const auto variable = BindlessImageVariable(state, image_resource);
		const auto pointer_type =
		    state.builder.Type(spv::OpTypePointer, spv::StorageClassUniformConstant, type);
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, pointer_type, pointer, variable,
		                          state.bindless_slot);
		state.builder.AddAnnotation(spv::OpDecorate, pointer, spv::DecorationNonUniform);
		const auto image = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, type, image, pointer);
		state.builder.AddAnnotation(spv::OpDecorate, image, spv::DecorationNonUniform);
		return image;
	}
	const auto pointer = ImageDescriptorPointer(state, resource, mip, array_index);
	const auto image = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, ImageType(state, ImageResourceAt(state, resource)),
	                          image, pointer);
	MarkRtNonUniform(state, image,
	                 image_resource.resource_class == IR::ImageResourceClass::Storage
	                     ? spv::CapabilityStorageImageArrayNonUniformIndexing
	                     : spv::CapabilitySampledImageArrayNonUniformIndexing);
	return image;
}

uint32_t LoadSamplerDescriptor(EmitterState& state, uint32_t sampler) {
	const auto sampler_type = state.builder.Type(spv::OpTypeSampler);
	const auto pointer_type =
	    state.builder.Type(spv::OpTypePointer, spv::StorageClassUniformConstant, sampler_type);
	if (state.program.info.samplers.at(sampler).bindless) {
		EXIT_IF(state.bindless_sampler_variable == 0 || state.bindless_sampler_slot == 0);
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, pointer_type, pointer,
		                          state.bindless_sampler_variable, state.bindless_sampler_slot);
		state.builder.AddAnnotation(spv::OpDecorate, pointer, spv::DecorationNonUniform);
		const auto sampler_id = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, sampler_type, sampler_id, pointer);
		state.builder.AddAnnotation(spv::OpDecorate, sampler_id, spv::DecorationNonUniform);
		return sampler_id;
	}
	const auto array_index =
	    ResourceForDescriptor(state, IR::DescriptorBindingKind::Samplers, sampler);
	const auto pointer = DescriptorElementPointer(
	    state, pointer_type, state.sampler_variable,
	    RtPlaced(state, RtRecordSlot::SamplerArray, sampler, array_index),
	    IR::DescriptorBindingKind::Samplers, sampler, "sampler descriptor array was not emitted");
	const auto sampler_id = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, sampler_type, sampler_id, pointer);
	MarkRtNonUniform(state, sampler_id, spv::CapabilitySampledImageArrayNonUniformIndexing);
	return sampler_id;
}

uint32_t MakeSampledImage(EmitterState& state, uint32_t resource, uint32_t sampler_id, uint32_t mip,
                          uint32_t array_index) {
	const auto& image_resource = ImageResourceAt(state, resource);
	EXIT_IF(image_resource.resource_class != IR::ImageResourceClass::Sampled);
	const auto  image          = LoadImageDescriptor(state, resource, mip, array_index);
	const auto  sampled_image = state.builder.AllocateId();
	const auto  sampled_type =
	    state.builder.Type(spv::OpTypeSampledImage, ImageType(state, image_resource));
	state.builder.AddFunction(spv::OpSampledImage, sampled_type, sampled_image, image, sampler_id);
	if (array_index != 0u) {
		state.builder.RequireExtension("SPV_EXT_descriptor_indexing");
		state.builder.RequireCapability(spv::CapabilityShaderNonUniform);
		state.builder.RequireCapability(spv::CapabilitySampledImageArrayNonUniformIndexing);
	}
	// A bindless sampler is loaded NonUniform; the sampled image built from it is too. Only this
	// instruction's sampler counts (state.bindless_sampler_slot is set for it by EmitImage, and
	// LoadSamplerDescriptor requires it for a bindless one): a plain sampler in a shader that also
	// has bindless ones samples uniformly. KYTY_SAMPLED_NONUNIFORM_ANY=1 restores the old rule
	// (NonUniform whenever any sampler of the program is bindless).
	static const bool any_rule = [] {
		const char* value = KYTY_ENV("KYTY_SAMPLED_NONUNIFORM_ANY");
		return value != nullptr && value[0] == '1';
	}();
	const bool bindless_sampler =
	    any_rule ? std::ranges::any_of(state.program.info.samplers,
	                                   [](const IR::SamplerResource& sampler) { return sampler.bindless; })
	             : state.bindless_sampler_slot != 0u;
	if (array_index != 0u || image_resource.bindless || bindless_sampler) {
		state.builder.AddAnnotation(spv::OpDecorate, sampled_image, spv::DecorationNonUniform);
	} else {
		// w87: a shared callable's image and sampler indices (RtRecordNonUniform).
		MarkRtNonUniform(state, sampled_image, spv::CapabilitySampledImageArrayNonUniformIndexing);
	}
	return sampled_image;
}

uint32_t ImageDescriptorPointer(EmitterState& state, uint32_t resource, uint32_t mip,
                                uint32_t array_index) {
	const auto& image = ImageResourceAt(state, resource);
	EXIT_IF(mip >= image.mip_count);
	const auto kind = IR::DescriptorBindingForImage(image);
	EXIT_IF(!kind.has_value());
	if (array_index == 0u) {
		const auto index = ResourceForDescriptor(state, *kind, resource) + mip;
		array_index      = RtPlaced(state, RtRecordSlot::ImageArray, (static_cast<uint32_t>(*kind) << 16u) | index, index);
	}
	const auto pointer_type = state.builder.Type(
	    spv::OpTypePointer, spv::StorageClassUniformConstant, ImageType(state, image));
	const uint32_t variable = state.image_variables[IR::ImageBindingIndex(*kind)];
	return DescriptorElementPointer(state, pointer_type, variable, array_index, *kind, resource,
	                                "image descriptor array was not emitted");
}

uint32_t LoadDynamicClassUintDescriptor(EmitterState& state, uint32_t resource) {
	auto image = ImageResourceAt(state, resource);
	EXIT_IF(!image.dynamic_class);
	image.numeric_class = Prospero::TextureNumericClass::Uint;
	const auto kind     = IR::DescriptorBindingForImage(image);
	EXIT_IF(!kind.has_value());
	const auto type         = ImageType(state, image);
	const auto pointer_type = state.builder.Type(spv::OpTypePointer, spv::StorageClassUniformConstant, type);
	const uint32_t variable = state.image_variables[IR::ImageBindingIndex(*kind)];
	const auto index        = ResourceForDescriptor(state, *kind, resource);
	const auto pointer      = DescriptorElementPointer(
        state, pointer_type, variable,
        RtPlaced(state, RtRecordSlot::ImageArray, (static_cast<uint32_t>(*kind) << 16u) | index, index),
        *kind, resource, "dynamic-class uint image descriptor array was not emitted");
	const auto loaded = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, loaded, pointer);
	MarkRtNonUniform(state, loaded,
	                 image.resource_class == IR::ImageResourceClass::Storage
	                     ? spv::CapabilityStorageImageArrayNonUniformIndexing
	                     : spv::CapabilitySampledImageArrayNonUniformIndexing);
	return loaded;
}

uint32_t DynamicClassIsUint(EmitterState& state, uint32_t resource) {
	const auto word = EmitShaderDataDwordLoad(state, state.program.bindings.ImageClassDword());
	const auto bit  = EmitBinaryU32(state, spv::OpBitwiseAnd,
	                                EmitBinaryU32(state, spv::OpShiftRightLogical, word,
	                                              RtPlaced(state, RtRecordSlot::ImageResource, resource, resource)),
	                                ConstantU32(state, 1u));
	return Binary(state, spv::OpINotEqual, TypeBool(state), bit, ConstantU32(state, 0u));
}

uint32_t DynamicLayerIs2D(EmitterState& state, uint32_t resource) {
	const auto word = EmitShaderDataDwordLoad(state, state.program.bindings.ImageLayerDword());
	const auto bit  = EmitBinaryU32(state, spv::OpBitwiseAnd,
	                                EmitBinaryU32(state, spv::OpShiftRightLogical, word,
	                                              RtPlaced(state, RtRecordSlot::ImageResource, resource, resource)),
	                                ConstantU32(state, 1u));
	return Binary(state, spv::OpINotEqual, TypeBool(state), bit, ConstantU32(state, 0u));
}

uint32_t DynamicImage3DIs2D(EmitterState& state, uint32_t resource) {
	const auto word = EmitShaderDataDwordLoad(state, state.program.bindings.ImageDim3DDword());
	const auto bit  = EmitBinaryU32(state, spv::OpBitwiseAnd,
	                                EmitBinaryU32(state, spv::OpShiftRightLogical, word,
	                                              RtPlaced(state, RtRecordSlot::ImageResource, resource, resource)),
	                                ConstantU32(state, 1u));
	return Binary(state, spv::OpINotEqual, TypeBool(state), bit, ConstantU32(state, 0u));
}

uint32_t DynamicCubeIs(EmitterState& state, uint32_t resource) {
	const auto word = EmitShaderDataDwordLoad(state, state.program.bindings.ImageCubeDword());
	const auto bit  = EmitBinaryU32(state, spv::OpBitwiseAnd,
	                                EmitBinaryU32(state, spv::OpShiftRightLogical, word,
	                                              RtPlaced(state, RtRecordSlot::ImageResource, resource, resource)),
	                                ConstantU32(state, 1u));
	return Binary(state, spv::OpINotEqual, TypeBool(state), bit, ConstantU32(state, 0u));
}

uint32_t SelectVector(EmitterState& state, uint32_t type, uint32_t components, uint32_t condition,
                      uint32_t if_true, uint32_t if_false) {
	if (components <= 1u) {
		return Select(state, type, condition, if_true, if_false);
	}
	const auto bools = state.builder.AllocateId();
	std::vector<uint32_t> words {static_cast<uint32_t>(spv::OpCompositeConstruct), TypeBoolVector(state, components), bools};
	for (uint32_t i = 0; i < components; i++) {
		words.push_back(condition);
	}
	state.builder.AddFunction(words);
	return Select(state, type, bools, if_true, if_false);
}

uint32_t SelectU32x4(EmitterState& state, uint32_t condition, uint32_t if_true, uint32_t if_false) {
	const auto bool4 = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeBoolVector(state, 4), bool4, condition,
	                          condition, condition, condition);
	return Select(state, TypeU32Vector(state, 4), bool4, if_true, if_false);
}

void EmitStorageImageWrite(EmitterState& state, uint32_t resource, uint32_t mip_lod, uint32_t coord,
                           uint32_t texel) {
	const auto& image = ImageResourceAt(state, resource);
	EXIT_IF(image.resource_class != IR::ImageResourceClass::Storage);
	if (!image.atomic) {
		state.builder.RequireCapability(spv::CapabilityStorageImageWriteWithoutFormat);
	}
	const auto EmitWrite = [&](uint32_t mip) {
		state.builder.AddFunction(spv::OpImageWrite, LoadImageDescriptor(state, resource, mip),
		                          coord, texel);
	};
	if (image.mip_mode != IR::ImageMipMode::Dynamic) {
		EmitWrite(0);
		return;
	}
	EmitIndexSwitch(state, mip_lod, image.mip_count, 0, EmitWrite);
}

spv::ExecutionModel ExecutionModelForStage(ShaderType stage) {
	switch (stage) {
		case ShaderType::Local:
		case ShaderType::Vertex: return spv::ExecutionModelVertex;
		case ShaderType::TessellationControl: return spv::ExecutionModelTessellationControl;
		case ShaderType::TessellationEvaluation: return spv::ExecutionModelTessellationEvaluation;
		case ShaderType::Mesh: return spv::ExecutionModelMeshEXT; // MeshEXT
		case ShaderType::Pixel: return spv::ExecutionModelFragment;
		default: return spv::ExecutionModelGLCompute;
	}
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
