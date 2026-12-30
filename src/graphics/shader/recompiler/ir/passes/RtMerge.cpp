#include "common/cachedGetenv.h"
#include "graphics/shader/recompiler/ir/passes/RtMerge.h"

#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderFunctions.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"

#include <mutex>
#include <map>
#include <set>
#include <vector>
#include <tuple>
#include <cstdio>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

// The instructions whose flags are MemoryFlags (an index into memory_info), as the translator emits
// them (Translator::AddMemoryInfo) and Program.cpp's validator checks them.
bool CarriesMemoryInfo(ValueOpcode op) {
	return op == ValueOpcode::ReadConstBuffer || op == ValueOpcode::GetScratchResource ||
	       BufferAccessOf(op) != BufferAccess::None || SharedAccessOf(op) != SharedAccess::None ||
	       AddressOpcodeInfoOf(op).access != AddressAccess::None ||
	       ImageOpcodeInfoOf(op).access != ImageAccess::None;
}

bool IsBufferKind(ResourceKind kind) {
	return kind == ResourceKind::Buffer || kind == ResourceKind::ScalarBuffer ||
	       kind == ResourceKind::IndirectBuffer;
}

const char* Unmergeable(const Program& callee) {
	if (!callee.resource_tracking_complete || !callee.srt_plan_complete) {
		return "its resources are not fully tracked";
	}
	if (callee.dispatcher_fallback) {
		return "it uses the dispatcher fallback";
	}
	if (!callee.srt_reads.empty()) {
		return "it reads the flattened SRT";
	}
	if (!callee.buffer_writes.empty()) {
		return "it has bounded buffer writes";
	}
	if (callee.uniform_fill.fill.kind != UniformFillKind::None) {
		return "it has a uniform fill";
	}
	if (callee.rt_role != RtRole::Callable || !callee.rt_modules.empty()) {
		return "it is not a single callable";
	}
	for (const auto& buffer: callee.info.buffers) {
		if (buffer.indirect_root != BufferResource::NoIndirectBuffer || buffer.table_read ||
		    buffer.gpu_records_flat != BufferResource::NoGpuRecords || buffer.gpu_records_ssa ||
		    buffer.indirect_search_iterations != 0u) {
			return "it reads a buffer through a GPU table or with GPU-sized records";
		}
	}
	for (const auto& image: callee.info.images) {
		if (image.indirect_search_iterations != 0u) {
			return "it enumerates an image table";
		}
	}
	for (const auto& source: callee.descriptor_sources) {
		if (source.indirect_descriptor.has_value() && !source.indirect_descriptor->bindless) {
			return "it enumerates an indirect descriptor";
		}
	}
	return nullptr;
}

bool ImmediateSource(const DescriptorSource& source, std::array<uint32_t, 8>& words) {
	if (source.indirect_descriptor.has_value() || source.bindless_sampler.has_value() || source.dword_count == 0) {
		return false;
	}
	for (uint32_t i = 0; i < source.dword_count; i++) {
		const auto value = source.dwords[i].Resolve();
		if (!value.IsImmediate() || value.GetType() != Type::U32) {
			return false;
		}
		words[i] = value.U32();
	}
	return true;
}

// An image of the program equal to the callee's image k: both looked up on the GPU by address or
// by value (nothing the host evaluates), with the same binding and use.
uint32_t SharedImage(const Program& program, const Program& callee, uint32_t k) {
	const auto& image  = callee.info.images[k];
	const auto& source = callee.descriptor_sources[image.source];
	if (!source.indirect_descriptor.has_value() || !source.indirect_descriptor->bindless ||
	    !(source.indirect_descriptor->address || source.indirect_descriptor->value) ||
	    image.indirect_root != ImageResource::NoIndirectImage || !image.indirect_resources.empty()) {
		return UINT32_MAX;
	}
	const auto& indirect = *source.indirect_descriptor;
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		auto other = program.info.images[i];
		const auto& other_source = program.descriptor_sources[other.source];
		if (!other_source.indirect_descriptor.has_value()) continue;
		const auto& other_indirect = *other_source.indirect_descriptor;
		if (other_indirect.bindless != indirect.bindless || other_indirect.address != indirect.address ||
		    other_indirect.value != indirect.value || other_indirect.storage != indirect.storage ||
		    other_indirect.key_shift != indirect.key_shift || other_indirect.key_mask != indirect.key_mask) {
			continue;
		}
		other.source       = image.source;
		other.first_use_pc = image.first_use_pc;
		if (other == image) {
			return i;
		}
	}
	return UINT32_MAX;
}

// A sampler of the program with the same constant S# and use as the callee's sampler k.
uint32_t SharedSampler(const Program& program, const Program& callee, uint32_t k) {
	const auto& sampler = callee.info.samplers[k];
	std::array<uint32_t, 8> words {};
	if (sampler.bindless || !ImmediateSource(callee.descriptor_sources[sampler.source], words)) {
		return UINT32_MAX;
	}
	const auto count = callee.descriptor_sources[sampler.source].dword_count;
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		auto other = program.info.samplers[i];
		std::array<uint32_t, 8> other_words {};
		if (other.bindless || program.descriptor_sources[other.source].dword_count != count ||
		    !ImmediateSource(program.descriptor_sources[other.source], other_words) || other_words != words) {
			continue;
		}
		other.source         = sampler.source;
		other.first_use_pc   = sampler.first_use_pc;
		other.snapshot_index = sampler.snapshot_index;
		if (other == sampler) {
			return i;
		}
	}
	return UINT32_MAX;
}

} // namespace

bool MergeRtCallables(Program& raygen, std::vector<Program>& callables, std::string& reason) {
	if (raygen.rt_role != RtRole::Raygen || !raygen.rt_modules.empty()) {
		reason = "the main program is not a ray-generation shader";
		return false;
	}
	for (size_t i = 0; i < callables.size(); i++) {
		if (const char* why = Unmergeable(callables[i]); why != nullptr) {
			reason = fmt::format("callable {}: {}", i, why);
			return false;
		}
	}
	if (raygen.block_info.size() != raygen.blocks.size()) {
		reason = "the ray-generation program's block metadata does not match its blocks";
		return false;
	}
	for (const auto& callee: callables) {
		if (callee.block_info.size() != callee.blocks.size()) {
			reason = "a callable's block metadata does not match its blocks";
			return false;
		}
	}
	raygen.rt_modules.push_back({.role           = RtRole::Raygen,
	                             .first_block    = 0,
	                             .block_count    = static_cast<uint32_t>(raygen.blocks.size()),
	                             .scratch_dwords = raygen.scratch_dwords});
	raygen.buffer_writes_bounded.resize(raygen.info.buffers.size(), 0u);
	for (auto& callee: callables) {
		const auto buffer_base  = static_cast<uint32_t>(raygen.info.buffers.size());
		const auto source_base  = static_cast<uint32_t>(raygen.descriptor_sources.size());
		const auto memory_base  = static_cast<uint32_t>(raygen.memory_info.size());
		const auto remap_buffer = [&](uint32_t& index) { index += buffer_base; };

		// Images and samplers: one the program already has an equal of is shared (callables of
		// one shader sample through the same kind of GPU-addressed image with the same constant
		// sampler; 70 callables would otherwise pass every limit).
		std::vector<uint32_t> image_map(callee.info.images.size());
		for (uint32_t k = 0; k < callee.info.images.size(); k++) {
			auto image = callee.info.images[k];
			image.source += source_base;
			const auto shared = SharedImage(raygen, callee, k);
			if (shared != UINT32_MAX) {
				image_map[k] = shared;
				continue;
			}
			image_map[k] = static_cast<uint32_t>(raygen.info.images.size());
			raygen.info.images.push_back(std::move(image));
		}
		const auto remap_image = [&](uint32_t& index) {
			if (index < image_map.size()) index = image_map[index];
		};
		for (uint32_t k = 0; k < callee.info.images.size(); k++) {
			auto& image = raygen.info.images[image_map[k]];
			if (image.source < source_base) {
				continue; // shared with an earlier one
			}
			if (image.indirect_root != ImageResource::NoIndirectImage) {
				remap_image(image.indirect_root);
			}
			for (auto& child: image.indirect_resources) {
				remap_image(child);
			}
		}
		std::vector<uint32_t> sampler_map(callee.info.samplers.size());
		for (uint32_t k = 0; k < callee.info.samplers.size(); k++) {
			const auto shared = SharedSampler(raygen, callee, k);
			if (shared != UINT32_MAX) {
				sampler_map[k] = shared;
				continue;
			}
			auto sampler = callee.info.samplers[k];
			sampler.source += source_base;
			sampler_map[k]         = static_cast<uint32_t>(raygen.info.samplers.size());
			sampler.snapshot_index = sampler_map[k];
			raygen.info.samplers.push_back(sampler);
		}
		const auto remap_sampler = [&](uint32_t& index) {
			if (index < sampler_map.size()) index = sampler_map[index];
		};

		for (auto buffer: callee.info.buffers) {
			buffer.source += source_base;
			if (buffer.image_alias != BufferResource::NoImageAlias) {
				remap_image(buffer.image_alias);
			}
			for (auto& child: buffer.indirect_resources) {
				remap_buffer(child);
			}
			raygen.info.buffers.push_back(std::move(buffer));
		}
		raygen.buffer_writes_bounded.resize(raygen.info.buffers.size(), 0u);
		for (auto pair: callee.info.sampled_pairs) {
			remap_image(pair.image);
			remap_sampler(pair.sampler);
			if (std::ranges::none_of(raygen.info.sampled_pairs, [&](const SampledResourcePair& other) {
				    return other.image == pair.image && other.sampler == pair.sampler;
			    })) {
				raygen.info.sampled_pairs.push_back(pair);
			}
		}
		raygen.info.uses_dma = raygen.info.uses_dma || callee.info.uses_dma;

		for (auto source: callee.descriptor_sources) {
			if (source.indirect_descriptor.has_value()) {
				auto& indirect = *source.indirect_descriptor;
				if (indirect.material_source != UINT32_MAX) {
					indirect.material_source += source_base;
				}
				indirect.table_source += source_base;
				for (auto& index: indirect.sources) {
					index += source_base;
				}
			}
			raygen.descriptor_sources.push_back(std::move(source));
		}
		for (auto memory: callee.memory_info) {
			if (IsBufferKind(memory.kind)) {
				remap_buffer(memory.resource);
			} else if (memory.kind == ResourceKind::Image) {
				remap_image(memory.resource);
				remap_sampler(memory.sampler);
			} else if (memory.kind == ResourceKind::Sampler) {
				remap_sampler(memory.resource);
				remap_sampler(memory.sampler);
			}
			if (memory.table_resource != UINT32_MAX) {
				remap_buffer(memory.table_resource);
			}
			raygen.memory_info.push_back(memory);
		}

		const auto first_block = static_cast<uint32_t>(raygen.blocks.size());
		for (auto* block: callee.blocks) {
			for (auto& inst: *block) {
				const auto op = inst.GetOpcode();
				if (op == ValueOpcode::GetBufferResource) {
					inst.SetFlags(inst.Flags<uint32_t>() + buffer_base);
				} else if (op == ValueOpcode::GetImageResource) {
					auto index = inst.Flags<uint32_t>();
					remap_image(index);
					inst.SetFlags(index);
				} else if (op == ValueOpcode::GetSamplerResource) {
					auto index = inst.Flags<uint32_t>();
					remap_sampler(index);
					inst.SetFlags(index);
				} else if (CarriesMemoryInfo(op)) {
					auto flags = inst.Flags<MemoryFlags>();
					flags.index += memory_base;
					inst.SetFlags(flags);
				}
			}
			raygen.blocks.push_back(block);
		}
		for (auto& info: callee.block_info) {
			raygen.block_info.push_back(std::move(info));
		}
		callee.block_info.clear();
		for (auto& storage: callee.block_storage) {
			raygen.block_storage.push_back(std::move(storage));
		}
		callee.block_storage.clear();
		callee.blocks.clear();
		raygen.value_storage.splice(raygen.value_storage.end(), callee.value_storage);
		raygen.rt_modules.push_back({.role           = RtRole::Callable,
		                             .first_block    = first_block,
		                             .block_count    = static_cast<uint32_t>(raygen.blocks.size()) - first_block,
		                             .scratch_dwords = callee.scratch_dwords,
		                             .code_hash      = callee.rt_code_hash});

		raygen.requires_specialization_memory |= callee.requires_specialization_memory;
		raygen.capture_specialization_reads |= callee.capture_specialization_reads;
		raygen.scratch_dwords     = std::max(raygen.scratch_dwords, callee.scratch_dwords);
		raygen.has_address_writes = raygen.has_address_writes || callee.has_address_writes;
	}
	// w188: how near the limits; KYTY_RT_TEST_BUFFERS=<n> (a test): as if the limit were n.
	static const size_t max_buffers = [] {
		const char* value = KYTY_ENV("KYTY_RT_TEST_BUFFERS");
		return value != nullptr ? static_cast<size_t>(std::strtoul(value, nullptr, 10)) : static_cast<size_t>(ShaderInfo::MaxBuffers);
	}();
	std::fprintf(stderr, "[rt-merge] %016llx: %zu callables, %zu of %zu buffers, %zu of %zu images\n",
	             static_cast<unsigned long long>(raygen.shader_hash), raygen.rt_modules.size(), raygen.info.buffers.size(), max_buffers,
	             raygen.info.images.size(), static_cast<size_t>(ShaderInfo::MaxImages));
	Decoder::RtNoteCrowded(raygen.shader_hash, raygen.info.buffers.size() * 100 > max_buffers * 75 ||
	                                               raygen.info.images.size() * 100 > ShaderInfo::MaxImages * 75 ||
	                                               raygen.info.samplers.size() * 100 > ShaderInfo::MaxSamplers * 75 ||
	                                               raygen.info.sampled_pairs.size() * 100 > ShaderInfo::MaxSampledPairs * 75); // w189
	if (raygen.info.buffers.size() > max_buffers || raygen.info.images.size() > ShaderInfo::MaxImages ||
	    raygen.info.samplers.size() > ShaderInfo::MaxSamplers ||
	    raygen.info.sampled_pairs.size() > ShaderInfo::MaxSampledPairs) {
		reason = fmt::format("{} buffers, {} images, {} samplers, {} sampled pairs together: above the shader limits",
		                     raygen.info.buffers.size(), raygen.info.images.size(), raygen.info.samplers.size(),
		                     raygen.info.sampled_pairs.size());
		return false;
	}
	return true;
}

namespace {

bool PayloadSlot(const Inst& inst, uint32_t& slot) {
	const auto value = inst.Arg(0).Resolve();
	if (!value.IsImmediate() || value.GetType() != Type::U32) {
		return false;
	}
	slot = value.U32();
	return true;
}

void EraseInvalidated(Program& program, const std::unordered_set<const Inst*>& removed) {
	for (auto* block: program.blocks) {
		std::erase_if(block->Instructions(), [&](const Inst& inst) { return removed.contains(&inst); });
	}
}

} // namespace

// w192: one payload for all ray-tracing shaders and sessions. The hit shaders are the same ones in every split, but
// each split had its own slot places, its own set of stores worth keeping (what ITS ray generation reads) and its own
// rarely read slots, so a material was compiled again for each of the four shaders and whenever a target set changed
// (190 slow libraries in a run, none in two shaders; 520 s of builds with the reflections hidden). These three sets are
// shared now, only grow, and are kept in _ShaderCache/rt_shared_*.txt. KYTY_RT_SHARED_PAYLOAD=0: each its own.
struct RtSharedPayload {
	std::mutex                   mutex;
	std::map<uint32_t, uint32_t> place;  // slot -> place
	std::set<uint32_t>           out;    // read by some ray generation after its call
	std::set<uint32_t>           common; // read by several callables, or written: an argument, never cut as rare
	static bool On() {
		static const bool on = [] {
			const char* value = KYTY_ENV("KYTY_RT_SHARED_PAYLOAD");
			return value == nullptr || value[0] != '0';
		}();
		return on;
	}
	static RtSharedPayload& Get() {
		static RtSharedPayload shared;
		return shared;
	}
	static std::vector<uint32_t> Read(const char* path) {
		std::vector<uint32_t> result;
		if (FILE* file = std::fopen(path, "r"); file != nullptr) {
			uint32_t slot = 0;
			while (result.size() < 1024u && std::fscanf(file, "%u", &slot) == 1) result.push_back(slot);
			std::fclose(file);
		}
		return result;
	}
	template <class Slots> static void Write(const char* path, const Slots& slots) {
		if (FILE* file = std::fopen(path, "w"); file != nullptr) {
			for (const auto slot: slots) std::fprintf(file, "%u\n", slot);
			std::fclose(file);
		}
	}
	static constexpr const char* PlacePath  = "_ShaderCache/rt_shared_place.txt";
	static constexpr const char* OutPath    = "_ShaderCache/rt_shared_out.txt";
	static constexpr const char* CommonPath = "_ShaderCache/rt_shared_common.txt";

private:
	RtSharedPayload() {
		for (const auto slot: Read(PlacePath)) place.try_emplace(slot, static_cast<uint32_t>(place.size()));
		for (const auto slot: Read(OutPath)) out.insert(slot);
		for (const auto slot: Read(CommonPath)) common.insert(slot);
		std::fprintf(stderr, "[rt-shared-payload] %zu places, %zu read after a call, %zu common\n", place.size(), out.size(), common.size());
	}
};

// w165, KYTY_RT_PAYLOAD_PACK=1: the payload is declared with the slots still in use only. NVIDIA's compiler
// copies a callable's whole incoming payload back at its end: with 364 slots declared and ~130 used, every call
// loaded some 235 slots nobody uses and stored all 364 (spvsize + nvdisasm, Dec 24: ~600 stack slots in every
// callable whatever its size). A slot keeps its place for the session, so a new generation reuses the libraries.
static void PackRtPayload(Program& raygen, std::vector<Program>& callables, std::string& stats) {
	static const bool pack = [] {
		const char* value = KYTY_ENV("KYTY_RT_PAYLOAD_PACK");
		return value != nullptr && value[0] == '1';
	}();
	if (!pack) {
		return;
	}
	const auto each = [&](const auto& visit) {
		const auto walk = [&](Program& program) {
			for (auto* block: program.blocks) {
				for (auto& inst: block->Instructions()) {
					uint32_t slot = 0;
					if ((inst.GetOpcode() == ValueOpcode::PayloadLoad || inst.GetOpcode() == ValueOpcode::PayloadStore) &&
					    PayloadSlot(inst, slot)) {
						visit(inst, slot);
					}
				}
			}
		};
		walk(raygen);
		for (auto& callee: callables) walk(callee);
	};
	std::set<uint32_t> used;
	each([&](Inst&, uint32_t slot) { used.insert(slot); });
	if (used.empty()) {
		return;
	}
	static std::mutex                                                   mutex;
	static std::unordered_map<uint64_t, std::map<uint32_t, uint32_t>>  places;
	const bool                                                          shared = RtSharedPayload::On();
	std::lock_guard                                                     lock(shared ? RtSharedPayload::Get().mutex : mutex);
	auto&                                                               place = shared ? RtSharedPayload::Get().place : places[raygen.shader_hash];
	// w183: the size is part of every callable's code: each step of 8 words compiled all of them again (260-360
	// libraries, 250-310 s on the one thread the memory left; 80, 120, 128, 136 words within an hour). It grows in
	// steps of 64, and the places are kept across sessions, so a session starts with what the last one ended with.
	// KYTY_RT_PAYLOAD_STEPS=0: steps of 8, nothing kept.
	static const bool steps = [] {
		const char* value = KYTY_ENV("KYTY_RT_PAYLOAD_STEPS");
		return value == nullptr || value[0] != '0';
	}();
	const auto path = shared ? std::string(RtSharedPayload::PlacePath) : fmt::format("_ShaderCache/rt_payload_{:016x}.txt", raygen.shader_hash);
	if (steps && place.empty()) {
		if (FILE* file = std::fopen(path.c_str(), "r"); file != nullptr) {
			uint32_t slot = 0;
			while (place.size() < 1024u && std::fscanf(file, "%u", &slot) == 1) {
				place.try_emplace(slot, static_cast<uint32_t>(place.size()));
			}
			std::fclose(file);
		}
	}
	const size_t before = place.size();
	for (const auto slot: used) {
		place.try_emplace(slot, static_cast<uint32_t>(place.size()));
	}
	if (steps && place.size() != before) {
		std::vector<uint32_t> order(place.size());
		for (const auto& [slot, at]: place) order[at] = slot;
		if (FILE* file = std::fopen(path.c_str(), "w"); file != nullptr) {
			for (const auto slot: order) std::fprintf(file, "%u\n", slot);
			std::fclose(file);
		}
	}
	const auto     count = static_cast<uint32_t>(place.size());
	const uint32_t words = !steps ? (count + 7u) & ~7u : count <= 144u ? 144u : 144u + ((count - 144u + 63u) & ~63u);
	if (words >= raygen.rt_payload_words) {
		return;
	}
	each([&](Inst& inst, uint32_t slot) { inst.SetArg(0, Value(place.at(slot))); });
	stats += fmt::format(", packed {} -> {} words", raygen.rt_payload_words, words);
	raygen.rt_payload_words = words;
	for (auto& callee: callables) {
		callee.rt_payload_words = words;
	}
}

// w168, KYTY_RT_PAYLOAD_LIVE=1: which payload slots carry anything. A callable leaves its temporaries in the guest's
// registers; the ray generation shader loads them after the call and stores them again before the next one, so dead
// code elimination, module by module, sees a use on both sides. Here all modules are walked together, from what has
// an effect: a slot the ray generation really uses after a call keeps its stores in the callables (and its own, for
// the lanes that do not call); a slot a callable really uses keeps the ray generation's stores. The rest goes.
class RtPayloadLiveness {
	// w193: the slots a program itself uses: what its own effects need, its payload stores aside.
	static std::set<uint32_t> DirectLoads(Program& program) {
		std::set<uint32_t> result;
		std::vector<Inst*> pending;
		const auto         mark = [&](const Value& value) {
			auto* inst = value.TryInstruction();
			if (inst != nullptr && inst->Parent() != nullptr && !inst->live) {
				inst->live = true;
				pending.push_back(inst);
			}
		};
		for (auto* block: program.blocks) {
			for (auto& inst: *block) inst.live = false;
		}
		for (auto* block: program.blocks) {
			for (auto& inst: *block) {
				if (inst.GetOpcode() == ValueOpcode::PayloadStore) continue;
				bool root = inst.GetOpcode() != ValueOpcode::PayloadLoad && inst.MayHaveSideEffects();
				for (const auto& use: inst.Uses()) root |= use.user->Parent() == nullptr;
				if (root) mark(Value(&inst));
			}
		}
		for (const auto& info: program.block_info) {
			mark(info.condition);
			mark(info.indirect_target);
		}
		while (!pending.empty()) {
			auto* inst = pending.back();
			pending.pop_back();
			for (size_t arg = 0; arg < inst->NumArgs(); ++arg) mark(inst->Arg(arg));
			uint32_t slot = 0;
			if (inst->GetOpcode() == ValueOpcode::PayloadLoad && PayloadSlot(*inst, slot)) result.insert(slot);
		}
		return result;
	}
	// w193: the rare slots (KYTY_RT_PAYLOAD_RARE below: read by one material of hundreds, the caller's leftovers) are
	// cut BEFORE the walk. After it they had already kept every callable's store of its temporaries in them, and the
	// ray generation's loads and stores around the call (171 slots read back, up to 229 with that material).
	static void CutRareLoads(Program& raygen, std::vector<Program>& callables) {
		static const bool on = [] {
			const char* early = KYTY_ENV("KYTY_RT_PAYLOAD_RARE_EARLY");
			const char* rare  = KYTY_ENV("KYTY_RT_PAYLOAD_RARE");
			return (early == nullptr || early[0] != '0') && (rare == nullptr || rare[0] != '0');
		}();
		if (!on || !RtSharedPayload::On()) {
			return;
		}
		// w194: by the reader, not by how many read it: a material reads 40-53 slots, one to three of 250 read 110-250
		// (every register, the caller's leftovers). A slot only such ones read is no argument. The rule looks at a
		// callable's own code only, so it says the same in every target set. (With "read by one callable" two of them
		// in a set made all their slots arguments: 144 of 144 words.)
		static const size_t own_limit = [] {
			const char* value = KYTY_ENV("KYTY_RT_PAYLOAD_OWN_LIMIT");
			return value != nullptr ? static_cast<size_t>(std::strtoul(value, nullptr, 10)) : static_cast<size_t>(100);
		}();
		const auto                      back = DirectLoads(raygen);
		std::vector<std::set<uint32_t>> own;
		std::set<uint32_t>              read, rare;
		size_t                          most = 0;
		for (auto& callee: callables) {
			own.push_back(DirectLoads(callee));
			if (own.back().size() > own_limit) continue;
			most = std::max(most, own.back().size());
			read.insert(own.back().begin(), own.back().end());
		}
		{
			// (what an earlier set's normal materials read counts too, so a set without them says the same)
			auto&           shared = RtSharedPayload::Get();
			std::lock_guard lock(shared.mutex);
			const size_t    had = shared.common.size();
			shared.common.insert(read.begin(), read.end());
			// w195: what a callable leaves behind counts only where a ray generation uses it itself.
			const size_t had_out = shared.out.size();
			shared.out.insert(back.begin(), back.end());
			if (shared.out.size() != had_out) {
				std::fprintf(stderr, "[rt-shared-payload] %016llx: %zu more slots a ray generation uses after a call\n",
				             static_cast<unsigned long long>(raygen.shader_hash), shared.out.size() - had_out);
				RtSharedPayload::Write(RtSharedPayload::OutPath, shared.out);
			}
			if (shared.common.size() != had) RtSharedPayload::Write(RtSharedPayload::CommonPath, shared.common);
			for (const auto& slots: own) {
				if (slots.size() <= own_limit) continue;
				for (const auto slot: slots) {
					if (!shared.common.contains(slot)) rare.insert(slot);
				}
			}
		}
		std::fprintf(stderr, "[rt-payload] normal materials read %zu slots together, %zu at most\n", read.size(), most);
		size_t loads = 0, users = 0;
		for (size_t i = 0; i < callables.size(); i++) {
			if (std::ranges::none_of(own[i], [&](uint32_t slot) { return rare.contains(slot); })) continue;
			std::unordered_set<const Inst*> dropped;
			for (auto* block: callables[i].blocks) {
				for (auto& inst: block->Instructions()) {
					uint32_t slot = 0;
					if (inst.GetOpcode() == ValueOpcode::PayloadLoad && PayloadSlot(inst, slot) && rare.contains(slot)) {
						inst.ReplaceUsesWith(Value(0u));
						dropped.insert(&inst);
					}
				}
			}
			EraseInvalidated(callables[i], dropped);
			EliminateDeadCode(callables[i].blocks);
			loads += dropped.size();
			users++;
		}
		std::fprintf(stderr, "[rt-payload] %016llx: the ray generation itself reads %zu slots back; %zu slots only the leftover readers read cut first (%zu loads in %zu callables)\n",
		             static_cast<unsigned long long>(raygen.shader_hash), back.size(), rare.size(), loads, users);
	}

public:
	static void Run(Program& raygen, std::vector<Program>& callables) {
		static const bool on = [] {
			const char* value = KYTY_ENV("KYTY_RT_PAYLOAD_LIVE");
			return value != nullptr && value[0] == '1';
		}();
		if (!on) {
			return;
		}
		// A callable's store of the slot's own loaded value changes nothing.
		for (auto& callee: callables) {
			std::unordered_set<const Inst*> same;
			for (auto* block: callee.blocks) {
				for (auto& inst: block->Instructions()) {
					uint32_t slot = 0, from = 0;
					if (inst.GetOpcode() != ValueOpcode::PayloadStore) continue;
					if (!PayloadSlot(inst, slot)) return;
					const auto* source = inst.Arg(1).Resolve().TryInstruction();
					if (source != nullptr && source->GetOpcode() == ValueOpcode::PayloadLoad && PayloadSlot(*source, from) && from == slot) {
						inst.Invalidate();
						same.insert(&inst);
					}
				}
			}
			EraseInvalidated(callee, same);
		}
		CutRareLoads(raygen, callables); // w193
		std::unordered_map<uint32_t, std::vector<Inst*>> raygen_stores, callable_stores;
		std::vector<Inst*>                               pending[2]; // 0 the ray generation's, 1 the callables'
		const auto mark = [&](int side, const Value& value) {
			auto* inst = value.TryInstruction();
			if (inst != nullptr && inst->Parent() != nullptr && !inst->live) {
				inst->live = true;
				pending[side].push_back(inst);
			}
		};
		const auto collect = [&](Program& program, int side) {
			for (auto* block: program.blocks) {
				for (auto& inst: *block) inst.live = false;
			}
			for (auto* block: program.blocks) {
				for (auto& inst: *block) {
					uint32_t slot = 0;
					if (inst.GetOpcode() == ValueOpcode::PayloadStore) {
						if (!PayloadSlot(inst, slot)) return false;
						(side == 0 ? raygen_stores : callable_stores)[slot].push_back(&inst);
					} else if (inst.GetOpcode() == ValueOpcode::PayloadLoad) {
						if (!PayloadSlot(inst, slot)) return false;
						for (const auto& use: inst.Uses()) {
							if (use.user->Parent() == nullptr) mark(side, Value(&inst));
						}
					} else {
						bool root = inst.MayHaveSideEffects();
						for (const auto& use: inst.Uses()) root |= use.user->Parent() == nullptr;
						if (root) mark(side, Value(&inst));
					}
				}
			}
			for (const auto& info: program.block_info) {
				mark(side, info.condition);
				mark(side, info.indirect_target);
			}
			return true;
		};
		if (!collect(raygen, 0)) return;
		for (auto& callee: callables) {
			if (!collect(callee, 1)) return;
		}
		std::unordered_set<uint32_t> out, in; // used after a call; used by a callable
		const auto keep = [&](std::unordered_map<uint32_t, std::vector<Inst*>>& stores, int side, uint32_t slot) {
			for (auto* store: stores[slot]) mark(side, Value(store));
		};
		std::set<uint32_t> used_back; // w195
		// w196 (GPT, 12-25: one callable's output can be the next one's input without the ray generation using it):
		// KYTY_RT_PAYLOAD_HANDON=1 keeps those stores, as the guest's registers would. [rt-handon] names the slots.
		static const bool hand_on = [] {
			const char* value = KYTY_ENV("KYTY_RT_PAYLOAD_HANDON");
			return value != nullptr && value[0] == '1';
		}();
		const bool only_used = RtSharedPayload::On() && !hand_on && !(KYTY_ENV("KYTY_RT_PAYLOAD_RARE_EARLY") != nullptr);
		if (RtSharedPayload::On()) { // w192: what any ray generation reads back stays in every callable
			auto&           shared = RtSharedPayload::Get();
			std::lock_guard lock(shared.mutex);
			for (const auto slot: shared.out) keep(callable_stores, 1, slot);
			used_back = shared.out;
		}
		while (!pending[0].empty() || !pending[1].empty()) {
			const int side = pending[0].empty() ? 1 : 0;
			auto*     inst = pending[side].back();
			pending[side].pop_back();
			for (size_t arg = 0; arg < inst->NumArgs(); ++arg) mark(side, inst->Arg(arg));
			uint32_t slot = 0;
			if (inst->GetOpcode() != ValueOpcode::PayloadLoad || !PayloadSlot(*inst, slot)) continue;
			if (side == 0 && out.insert(slot).second) {
				// w195: a slot the ray generation only hands on to the next call (one material's leftovers reaching the
				// next) is no result: the callables do not store it, and it keeps the caller's value (CutRtPayload).
				if (!only_used || used_back.contains(slot)) keep(callable_stores, 1, slot);
				keep(raygen_stores, 0, slot);
			} else if (side == 1 && in.insert(slot).second) {
				keep(raygen_stores, 0, slot);
			}
		}
		if (RtSharedPayload::On()) {
			std::string slots;
			size_t      count = 0;
			for (const auto slot: std::set<uint32_t>(out.begin(), out.end())) {
				if (used_back.contains(slot) || !callable_stores.contains(slot)) continue;
				size_t readers = 0, writers = 0;
				for (auto& callee: callables) {
					bool reads = false, writes = false;
					for (auto* block: callee.blocks) {
						for (auto& inst: *block) {
							uint32_t at = 0;
							if (inst.GetOpcode() == ValueOpcode::PayloadLoad && inst.live && PayloadSlot(inst, at)) reads |= at == slot;
							if (inst.GetOpcode() == ValueOpcode::PayloadStore && PayloadSlot(inst, at)) writes |= at == slot;
						}
					}
					readers += reads ? 1u : 0u;
					writers += writes ? 1u : 0u;
				}
				slots += fmt::format(" {}:{}r/{}w", slot, readers, writers);
				count++;
			}
			std::fprintf(stderr, "[rt-handon] %016llx: %zu callables, %zu slots go from one call to the next only (%s):%s\n",
			             static_cast<unsigned long long>(raygen.shader_hash), callables.size(), count, only_used ? "not stored" : "stored", slots.c_str());
		}
		const size_t before_in = raygen_stores.size(), before_out = callable_stores.size();
		const auto   sweep     = [&](Program& program) {
			std::unordered_set<const Inst*> dropped;
			for (auto* block: program.blocks) {
				for (auto& inst: block->Instructions()) {
					if (inst.GetOpcode() == ValueOpcode::PayloadStore && !inst.live) {
						inst.Invalidate();
						dropped.insert(&inst);
					}
				}
			}
			EraseInvalidated(program, dropped);
			EliminateDeadCode(program.blocks);
		};
		sweep(raygen);
		for (auto& callee: callables) sweep(callee);
		std::string line;
		for (const auto slot: std::set<uint32_t>(in.begin(), in.end())) line += fmt::format(" {}", slot);
		line += " | after a call:";
		for (const auto slot: std::set<uint32_t>(out.begin(), out.end())) line += fmt::format(" {}", slot);
		std::fprintf(stderr, "[rt-payload-live] stored by the ray generation %zu, by callables %zu slots; really used by callables %zu, after a call %zu:%s\n",
		             before_in, before_out, in.size(), out.size(), line.c_str());
	}
};

void CutRtPayload(Program& raygen, std::vector<Program>& callables, std::string& stats) {
	RtPayloadLiveness::Run(raygen, callables); // w168
	std::unordered_set<uint32_t> read_slots;
	std::unordered_set<uint32_t> written_slots;
	size_t                       identity_stores = 0;
	// w155: which callables read how much of the payload ([rt-payload]).
	std::unordered_map<uint32_t, uint32_t>                     readers;
	std::vector<std::tuple<size_t, size_t, size_t, uint64_t>> loads_of; // loads, stores, index, address
	for (auto& callee: callables) {
		std::unordered_set<uint32_t> own_reads, own_writes;
		std::unordered_set<const Inst*> removed;
		for (auto* block: callee.blocks) {
			for (auto& inst: block->Instructions()) {
				uint32_t slot = 0;
				if (inst.GetOpcode() != ValueOpcode::PayloadStore || !PayloadSlot(inst, slot)) {
					continue;
				}
				const auto* source = inst.Arg(1).Resolve().TryInstruction();
				uint32_t    source_slot = 0;
				if (source != nullptr && source->GetOpcode() == ValueOpcode::PayloadLoad &&
				    PayloadSlot(*source, source_slot) && source_slot == slot) {
					inst.Invalidate();
					removed.insert(&inst);
				}
			}
		}
		identity_stores += removed.size();
		EraseInvalidated(callee, removed);
		EliminateDeadCode(callee.blocks);
		for (auto* block: callee.blocks) {
			for (auto& inst: block->Instructions()) {
				uint32_t slot = 0;
				if (inst.GetOpcode() == ValueOpcode::PayloadLoad && PayloadSlot(inst, slot)) {
					read_slots.insert(slot);
					if (own_reads.insert(slot).second) readers[slot]++;
				} else if (inst.GetOpcode() == ValueOpcode::PayloadStore && PayloadSlot(inst, slot)) {
					written_slots.insert(slot);
					own_writes.insert(slot);
				} else if (inst.GetOpcode() == ValueOpcode::PayloadStore || inst.GetOpcode() == ValueOpcode::PayloadLoad) {
					stats = "a payload slot is not an immediate: not cut";
					return;
				}
			}
		}
		loads_of.emplace_back(own_reads.size(), own_writes.size(), loads_of.size(), callee.rt_code_address);
	}
	{
		std::sort(loads_of.rbegin(), loads_of.rend());
		std::string line = "[rt-payload] loads/stores per callable:";
		for (size_t i = 0; i < loads_of.size(); i++) {
			if (i < 14 || i % 16 == 0) {
				line += fmt::format(" #{}:{}/{}@{:x}", i, std::get<0>(loads_of[i]), std::get<1>(loads_of[i]), std::get<3>(loads_of[i]));
			}
		}
		line += " | slots read by at least n callables:";
		for (const uint32_t n: {1u, 2u, 3u, 5u, 10u, 20u, 50u, 100u}) {
			size_t count = 0;
			for (const auto& [slot, users]: readers) count += users >= n ? 1u : 0u;
			line += fmt::format(" {}:{}", n, count);
		}
		std::fprintf(stderr, "%s\n", line.c_str());
	}
	// w156: one material of about 300 read 246 slots, the other ones 125 together: every ray stored 314 registers
	// for it at each call. The slots only one callable reads and none writes are the caller's temporaries, no
	// argument of the call: they read as 0 there, as an unwritten register does. KYTY_RT_PAYLOAD_RARE=0: as before.
	static const bool cut_rare = [] {
		const char* value = KYTY_ENV("KYTY_RT_PAYLOAD_RARE");
		return value == nullptr || value[0] != '0';
	}();
	if (cut_rare && callables.size() >= 20 && !RtSharedPayload::On()) { // (w194: CutRareLoads)
		std::unordered_set<uint32_t> rare;
		for (const auto& [slot, users]: readers) {
			if (users == 1 && !written_slots.contains(slot)) rare.insert(slot);
		}
		if (RtSharedPayload::On()) { // w192
			auto&           shared = RtSharedPayload::Get();
			std::lock_guard lock(shared.mutex);
			const size_t    had = shared.common.size();
			for (const auto& [slot, users]: readers) {
				if (!rare.contains(slot)) shared.common.insert(slot);
			}
			if (shared.common.size() != had) RtSharedPayload::Write(RtSharedPayload::CommonPath, shared.common);
			std::erase_if(rare, [&](uint32_t slot) { return shared.common.contains(slot); });
		}
		size_t loads = 0, users = 0;
		for (auto& callee: callables) {
			std::unordered_set<const Inst*> dropped;
			for (auto* block: callee.blocks) {
				for (auto& inst: block->Instructions()) {
					uint32_t slot = 0;
					if (inst.GetOpcode() == ValueOpcode::PayloadLoad && PayloadSlot(inst, slot) && rare.contains(slot)) {
						inst.ReplaceUsesWith(Value(0u));
						dropped.insert(&inst);
					}
				}
			}
			if (!dropped.empty()) {
				loads += dropped.size();
				users++;
				EliminateDeadCode(callee.blocks);
			}
		}
		std::string line;
		for (const auto slot: std::set<uint32_t>(rare.begin(), rare.end())) line += fmt::format(" {}", slot);
		for (const auto slot: rare) read_slots.erase(slot);
		std::fprintf(stderr, "[rt-payload] %zu slots read by one callable only read as 0 there (%zu loads in %zu callables), %zu left:%s\n",
		             rare.size(), loads, users, read_slots.size(), line.c_str());
	}
	// The ray generation side: the values stored before the call (per slot) stand in for the loads
	// after it of the slots no callable writes. Lanes that do not call keep what they stored, so a
	// slot a callable writes is stored too.
	std::unordered_map<uint32_t, Value> stored;
	std::unordered_set<const Inst*>     removed;
	std::unordered_set<uint32_t>        raygen_loads; // v443c: the slots the ray generation side loads back
	size_t                              kept_stores = 0;
	size_t                              kept_loads  = 0;
	size_t                              calls       = 0;
	for (auto* block: raygen.blocks) {
		stored.clear();
		bool after_call = false;
		for (auto& inst: block->Instructions()) {
			uint32_t slot = 0;
			if (inst.GetOpcode() == ValueOpcode::ExecuteCallable) {
				after_call = true;
				calls++;
				continue;
			}
			if (inst.GetOpcode() == ValueOpcode::PayloadStore && PayloadSlot(inst, slot)) {
				if (after_call) {
					stats = "a payload store follows the call in its block: not cut";
					return;
				}
				stored[slot] = inst.Arg(1);
				continue;
			}
			if (inst.GetOpcode() == ValueOpcode::PayloadLoad && PayloadSlot(inst, slot)) {
				if (!after_call || !stored.contains(slot)) {
					stats = "a payload load without its store before the call: not cut";
					return;
				}
				raygen_loads.insert(slot);
			}
		}
	}
	for (auto* block: raygen.blocks) {
		stored.clear();
		for (auto& inst: block->Instructions()) {
			uint32_t slot = 0;
			if (inst.GetOpcode() == ValueOpcode::PayloadStore && PayloadSlot(inst, slot)) {
				stored[slot] = inst.Arg(1);
				// (v443c: a slot this side never loads back, a callable's temporary it zeroes, is
				// stored only for a callable that reads it.)
				if (!read_slots.contains(slot) && (!written_slots.contains(slot) || !raygen_loads.contains(slot))) {
					inst.Invalidate();
					removed.insert(&inst);
				} else {
					kept_stores++;
				}
			} else if (inst.GetOpcode() == ValueOpcode::PayloadLoad && PayloadSlot(inst, slot)) {
				if (!written_slots.contains(slot)) {
					inst.ReplaceUsesWith(stored.at(slot));
				} else {
					kept_loads++;
				}
			}
		}
	}
	EraseInvalidated(raygen, removed);
	EliminateDeadCode(raygen.blocks);
	stats = fmt::format("payload cut: {} call(s), callables read {} / write {} slots, {} identity stores dropped, "
	                    "ray generation stores {} and loads {} slots",
	                    calls, read_slots.size(), written_slots.size(), identity_stores, kept_stores, kept_loads);
	PackRtPayload(raygen, callables, stats);
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
