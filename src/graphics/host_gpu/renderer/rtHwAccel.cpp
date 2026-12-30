#include "graphics/host_gpu/renderer/rtHwAccel.h"

#include "common/assert.h"
#include "common/cachedGetenv.h"
#include "gpu_tiler_shaders/rt_bvh_flatten_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/RtHw.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace Libs::Graphics {

namespace {

constexpr uint32_t kMaxQueue         = 1u << 18u;
constexpr uint32_t kMaxInstances     = 65536u;
constexpr uint32_t kTableEntries     = 32768u;
constexpr uint32_t kMaxWanted        = 4096u;
constexpr uint32_t kJobsPerKind      = 256u;
constexpr uint32_t kStagingTriangles = 2u << 20u;
constexpr uint32_t kMetaCapacity     = 16u << 20u;
constexpr uint64_t kAsPool           = 2ull << 30u;
constexpr uint32_t kSlots = 1024u, kSlice = 16384u;
// Work area words (rt_bvh_flatten.comp's W_ constants).
constexpr uint32_t W_HEADER_WORDS = 16u;
constexpr uint32_t W_QUEUE        = 16u;
constexpr uint32_t W_LOCKS        = W_QUEUE + kMaxQueue;
constexpr uint32_t W_SLICES       = W_LOCKS + kSlots;
constexpr uint32_t W_WSET         = W_SLICES + kSlots * kSlice;
constexpr uint32_t W_WLIST        = W_WSET + 8192u;
constexpr uint32_t W_COUNTS       = W_WLIST + kMaxWanted * 8u;
constexpr uint32_t W_LIVE         = W_COUNTS + 2u * kJobsPerKind;
constexpr uint32_t kWorkWords     = W_LIVE + 32768u;
// A readback slot: the header, the wanted list, the count jobs' counts.
constexpr uint32_t kSlotWords = W_HEADER_WORDS + kMaxWanted * 8u + 2u * kJobsPerKind + 2u; // + the last trace's counters
// Instance dword 15 & this != 0: the instances the reflection rays visit (shader e6d76d24 at 0x11c0).
constexpr uint32_t kInstanceMask = 0x68000000u;

struct PushConstants {
	uint64_t table;
	uint64_t work;
	uint64_t vertices;
	uint64_t metas;
	uint64_t instances;
	uint64_t blas_table;
	uint64_t jobs;
	uint32_t mode;
	uint32_t instance_mask;
	uint32_t max_queue;
	uint32_t max_instances;
	uint32_t table_mask;
	uint32_t job_count;
	uint32_t max_wanted;
	uint32_t job_offset;
};
static_assert(sizeof(PushConstants) == 88);

constexpr auto kStorage = vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress |
                          vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eTransferSrc;

std::unique_ptr<RtHwAccel> g_accel;

uint32_t TableHash(uint64_t address) {
	return (static_cast<uint32_t>(address) >> 8u) ^ (static_cast<uint32_t>(address >> 32u) * 0x9e3779b9u);
}

std::vector<uint64_t> g_table_keys(kTableEntries, 0);

} // namespace

bool RtHwAccel::Enabled() {
	static const bool on = [] {
		const char* hw    = KYTY_ENV("KYTY_RT_HW");
		const char* build = KYTY_ENV("KYTY_RT_HW_BUILD");
		return (hw != nullptr && hw[0] == '1') || (build != nullptr && build[0] == '1');
	}();
	return on;
}

RtHwAccel& RtHwAccel::Get(GraphicContext& graphics, CommandScheduler& scheduler) {
	if (g_accel == nullptr) {
		g_accel = std::make_unique<RtHwAccel>(graphics, scheduler);
	}
	return *g_accel;
}

RtHwAccel::RtHwAccel(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_graphics(graphics), m_scheduler(scheduler),
      m_work(graphics, scheduler, MemoryUsage::DeviceLocal, 0, kStorage, uint64_t {kWorkWords} * 4u),
      m_staging(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
                kStorage | vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
                uint64_t {kStagingTriangles} * 36u),
      m_metas(graphics, scheduler, MemoryUsage::DeviceLocal, 0, kStorage, uint64_t {kMetaCapacity} * 8u),
      m_meta_base(graphics, scheduler, MemoryUsage::DeviceLocal, 0, kStorage, uint64_t {kTableEntries} * 4u),
      m_table(graphics, scheduler, MemoryUsage::DeviceLocal, 0, kStorage, uint64_t {kTableEntries} * 32u),
      m_jobs(graphics, scheduler, MemoryUsage::DeviceLocal, 0, kStorage, uint64_t {2u * kJobsPerKind} * 32u),
      m_instances(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
                  kStorage | vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
                  uint64_t {kMaxInstances} * 64u),
      m_readback(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
                 uint64_t {kSlotWords} * 4u * 4u) {
	auto& device = graphics.device;
	const auto as_usage = vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR |
	                      vk::BufferUsageFlagBits::eShaderDeviceAddress;
	m_as_pool = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, as_usage, kAsPool);

	// The TLAS: kMaxInstances instances, the unused ones zero (inactive).
	m_tlas_geometry.geometryType                       = vk::GeometryTypeKHR::eInstances;
	m_tlas_geometry.geometry.instances.sType           = vk::StructureType::eAccelerationStructureGeometryInstancesDataKHR;
	m_tlas_geometry.geometry.instances.arrayOfPointers = VK_FALSE;
	m_tlas_geometry.geometry.instances.data.deviceAddress = m_instances.BufferDeviceAddress();
	m_tlas_info.type          = vk::AccelerationStructureTypeKHR::eTopLevel;
	m_tlas_info.flags         = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild;
	m_tlas_info.mode          = vk::BuildAccelerationStructureModeKHR::eBuild;
	m_tlas_info.geometryCount = 1;
	m_tlas_info.pGeometries   = &m_tlas_geometry;
	const uint32_t tlas_prims = kMaxInstances;
	vk::AccelerationStructureBuildSizesInfoKHR tlas_sizes {};
	device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, &m_tlas_info,
	                                             &tlas_prims, &tlas_sizes);
	// The scratch: the TLAS's or the largest BLAS one frame can build.
	vk::AccelerationStructureGeometryKHR probe {};
	probe.geometryType                           = vk::GeometryTypeKHR::eTriangles;
	probe.geometry.triangles.sType               = vk::StructureType::eAccelerationStructureGeometryTrianglesDataKHR;
	probe.geometry.triangles.vertexFormat        = vk::Format::eR32G32B32Sfloat;
	probe.geometry.triangles.vertexStride        = 12;
	probe.geometry.triangles.maxVertex           = kStagingTriangles * 3u - 1u;
	probe.geometry.triangles.indexType           = vk::IndexType::eNoneKHR;
	vk::AccelerationStructureBuildGeometryInfoKHR probe_info {};
	probe_info.type          = vk::AccelerationStructureTypeKHR::eBottomLevel;
	probe_info.flags         = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace;
	probe_info.geometryCount = 1;
	probe_info.pGeometries   = &probe;
	const uint32_t probe_prims = kStagingTriangles;
	vk::AccelerationStructureBuildSizesInfoKHR blas_sizes {};
	device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, &probe_info,
	                                             &probe_prims, &blas_sizes);
	m_scratch_size = std::max(blas_sizes.buildScratchSize, tlas_sizes.buildScratchSize) + 256u;
	m_scratch = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
	                                     vk::BufferUsageFlagBits::eStorageBuffer |
	                                         vk::BufferUsageFlagBits::eShaderDeviceAddress,
	                                     m_scratch_size);
	m_tlas_storage = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0, as_usage,
	                                          tlas_sizes.accelerationStructureSize);
	vk::AccelerationStructureCreateInfoKHR create {};
	create.buffer = m_tlas_storage->Handle();
	create.size   = tlas_sizes.accelerationStructureSize;
	create.type   = vk::AccelerationStructureTypeKHR::eTopLevel;
	RequireVulkanSuccess(device.createAccelerationStructureKHR(&create, nullptr, &m_tlas), "create RT TLAS");
	m_tlas_info.dstAccelerationStructure  = m_tlas;
	m_tlas_info.scratchData.deviceAddress = (m_scratch->BufferDeviceAddress() + 255u) & ~uint64_t {255u};
	m_tlas_range.primitiveCount           = kMaxInstances;

	const vk::DescriptorSetLayoutBinding page_binding {0, vk::DescriptorType::eStorageBuffer, 1,
	                                                  vk::ShaderStageFlagBits::eCompute, nullptr};
	vk::DescriptorSetLayoutCreateInfo set_info {};
	set_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	set_info.bindingCount = 1;
	set_info.pBindings    = &page_binding;
	RequireVulkanSuccess(device.createDescriptorSetLayout(&set_info, nullptr, &m_set_layout), "create RT flatten set layout");
	const vk::PushConstantRange  push_range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushConstants)};
	vk::PipelineLayoutCreateInfo layout_info {};
	layout_info.setLayoutCount         = 1;
	layout_info.pSetLayouts            = &m_set_layout;
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges    = &push_range;
	RequireVulkanSuccess(device.createPipelineLayout(&layout_info, nullptr, &m_layout), "create RT flatten layout");
	const auto                        module = CompileSPV(RT_BVH_FLATTEN_SPV, device);
	vk::PipelineShaderStageCreateInfo stage {};
	stage.stage  = vk::ShaderStageFlagBits::eCompute;
	stage.module = module;
	stage.pName  = "main";
	vk::ComputePipelineCreateInfo pipeline_info {};
	pipeline_info.stage  = stage;
	pipeline_info.layout = m_layout;
	const auto result    = device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &m_pipeline);
	device.destroyShaderModule(module, nullptr);
	RequireVulkanSuccess(result, "create RT flatten pipeline");

	{
		vk::QueryPoolCreateInfo stamps {};
		stamps.queryType  = vk::QueryType::eTimestamp;
		stamps.queryCount = 20; // w140: 4 rings x 5
		RequireVulkanSuccess(device.createQueryPool(&stamps, nullptr, &m_stamps), "create RT timestamps");
	}
	std::memset(m_readback.Mapped().data(), 0, m_readback.Size());
	m_readback.Flush(0, m_readback.Size());

	// The ray-generation shader reads these (ir/RtHw.h): baked into it when it is translated.
	vk::AccelerationStructureDeviceAddressInfoKHR tlas_address {};
	tlas_address.accelerationStructure = m_tlas;
	ShaderRecompiler::IR::RtHwTlasAddress().store(device.getAccelerationStructureAddressKHR(&tlas_address));
	ShaderRecompiler::IR::RtHwMetaAddress().store(m_metas.BufferDeviceAddress());
	ShaderRecompiler::IR::RtHwMetaBaseAddress().store(m_meta_base.BufferDeviceAddress());
	ShaderRecompiler::IR::RtHwWorkAddress().store(m_work.BufferDeviceAddress());
	std::fprintf(stderr,
	             "[rt-hw] builder v2 ready: BLAS pool %.0f MB, staging %u triangles a frame, %u instances, scratch %.0f MB\n",
	             static_cast<double>(kAsPool) / 1048576.0, kStagingTriangles, kMaxInstances,
	             static_cast<double>(m_scratch_size) / 1048576.0);
}

RtHwAccel::~RtHwAccel() {
	auto& device = m_graphics.device;
	for (auto& [address, record]: m_blas) {
		(void)address;
		device.destroyAccelerationStructureKHR(record.as, nullptr);
	}
	device.destroyAccelerationStructureKHR(m_tlas, nullptr);
	device.destroyQueryPool(m_stamps, nullptr);
	device.destroyPipeline(m_pipeline, nullptr);
	device.destroyPipelineLayout(m_layout, nullptr);
	device.destroyDescriptorSetLayout(m_set_layout, nullptr);
}

void RtHwAccel::AfterTrace(const CommandRecorder& command) {
	if (!m_stamp_open || m_frames == 0) {
		return;
	}
	m_stamp_open = false;
	command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, m_stamps, static_cast<uint32_t>((m_frames - 1u) % 4u) * 5u + 4u);
}

void RtHwAccel::Report(const uint32_t* header) {
	std::fprintf(stderr, "[rt-hw] GPU time %" PRIu64 " frames ago: builder %.2f ms (walk %.2f, objects %.2f, scene %.2f), trace %.2f ms, %zu refit objects\n", uint64_t {4}, m_build_ms,
	             m_part_ms[0], m_part_ms[1], m_part_ms[2], m_trace_ms, m_dynamic.size());
	{
		// w61: the ray-generation invocations launched (host-known launch widths) per frame since the
		// last report, to compare with the traces the GPU counted in one frame.
		static uint64_t last_launched = 0, last_frames = 0;
		const uint64_t  launched = g_rt_hw_launched.load(std::memory_order_relaxed);
		const uint64_t  frames   = m_frames > last_frames ? m_frames - last_frames : 1u;
		std::fprintf(stderr, "[rt-hw] launched %.0f ray-generation invocations per frame (%llu frames), %llu launches with a GPU-side size\n",
		             static_cast<double>(launched - last_launched) / static_cast<double>(frames),
		             static_cast<unsigned long long>(frames),
		             static_cast<unsigned long long>(g_rt_hw_indirect_launches.load(std::memory_order_relaxed)));
		last_launched = launched;
		last_frames   = m_frames;
	}
	std::fprintf(stderr,
	             "[rt-hw] frame %" PRIu64 ": %u traces (%u hits), %u far-out triangles dropped, %u insane transforms, %u instances listed, %u in the TLAS, %u BLAS wanted, %u missing pages, %u overflows; "
	             "%zu BLAS kept (%" PRIu64 " triangles, %.0f MB), %zu to count, %zu to build, %llu dropped%s\n",
	             m_frames - 4u, header[kSlotWords - 2u], header[kSlotWords - 1u], header[14], header[15], header[0], header[5], header[10], header[2], header[3], m_blas.size(), m_triangles_total,
	             static_cast<double>(m_as_used) / 1048576.0, m_to_count.size(), m_to_build.size(), static_cast<unsigned long long>(m_dropped_total),
	             m_full ? " (pool full)" : "");
}

void RtHwAccel::ReadBack(const CommandRecorder& command, uint32_t ring) {
	m_readback.Invalidate(0, m_readback.Size());
	if (m_frames >= 8u) {
		uint64_t   t[5] = {};
		const auto result = m_graphics.device.getQueryPoolResults(m_stamps, ring * 5u, 5, sizeof(t), t, sizeof(uint64_t),
		                                                         vk::QueryResultFlagBits::e64);
		if (result == vk::Result::eSuccess && t[3] >= t[0] && t[4] >= t[3]) {
			const double period = m_graphics.physical_device_properties.limits.timestampPeriod * 1e-6;
			m_build_ms          = static_cast<double>(t[3] - t[0]) * period;
			m_trace_ms          = static_cast<double>(t[4] - t[3]) * period;
			for (uint32_t i = 0; i < 3u; i++) {
				m_part_ms[i] = static_cast<double>(t[i + 1u] - t[i]) * period;
			}
		}
	}
	const auto* words = reinterpret_cast<const uint32_t*>(m_readback.Mapped().data()) + ring * kSlotWords;
	const uint32_t wanted = std::min(words[10], kMaxWanted);
	for (uint32_t i = 0; i < wanted; i++) {
		const auto*    w       = words + W_HEADER_WORDS + i * 8u;
		const uint64_t address = uint64_t {w[0]} | (uint64_t {w[1]} << 32u);
		if (address == 0 || m_pending.contains(address)) {
			continue;
		}
		if (const auto found = m_blas.find(address); found != m_blas.end() && found->second.sig == w[3]) {
			continue;
		}
		// w59 (KYTY_RT_HW_DYNAMIC=0: off): a BLAS the game refits (same topology, new bounds) a second
		// time is rebuilt in every frame from now on (Build), in the frame itself.
		static const bool dynamic = [] {
			const char* v = KYTY_ENV("KYTY_RT_HW_DYNAMIC");
			return v == nullptr || v[0] != '0';
		}();
		if (const auto found = m_blas.find(address); found != m_blas.end()) {
			if (found->second.topo != w[4]) {
				m_dynamic.erase(address); // rebuilt by the game: counted and built again below
			} else if (dynamic && (m_dynamic.contains(address) || ++found->second.refits >= 2u)) {
				if (m_dynamic.emplace(address, Wanted {address, w[2], w[3], found->second.count, w[4]}).second &&
				    m_dynamic.size() <= 64u) {
					std::fprintf(stderr, "[rt-hw] BLAS 0x%llx (%u triangles) is refit by the game: rebuilt every frame (%zu such)\n",
					             static_cast<unsigned long long>(address), found->second.count, m_dynamic.size());
				}
				continue;
			}
		}
		// w40 test knob: no refits (a BLAS kept is rebuilt only when its topology changed).
		static const bool no_refit = [] {
			const char* v = KYTY_ENV("KYTY_RT_HW_NO_REFIT");
			return v != nullptr && v[0] == '1';
		}();
		if (const auto found = m_blas.find(address); no_refit && found != m_blas.end() && found->second.topo == w[4]) {
			continue;
		}
		m_pending.insert(address);
		m_to_count.push_back({address, w[2], w[3], 0, w[4]});
	}
	auto& record = m_frame_records[(m_frames - 4u) % m_frame_records.size()];
	const auto* counts = words + W_HEADER_WORDS + kMaxWanted * 8u;
	for (size_t j = 0; j < record.counted.size(); j++) {
		auto job  = record.counted[j];
		job.count = counts[j];
		if (job.count == 0) {
			m_pending.erase(job.address);
		} else {
			m_to_build.push_back(job);
		}
	}
	record.counted.clear();
	// w39: a BLAS whose flatten job found it gone (the TLAS no longer used it): its table entry is
	// made stale, so it is left out and asked for again when it comes back.
	const auto* flattened = counts + kJobsPerKind;
	for (size_t j = 0; j < record.built.size(); j++) {
		if (flattened[j] == 0) {
			m_dynamic.erase(record.built[j].address); // w59: no longer in the TLAS
			const auto found = m_blas.find(record.built[j].address);
			if (found != m_blas.end()) {
				found->second.sig  = 0;
				found->second.topo = 0;
				TableWrite(command, found->first, found->second);
				m_dropped_total++;
			}
		}
	}
	record.built.clear();
	if ((m_frames % 120u) == 4u || m_frames < 12u) {
		Report(words);
	}
}

void RtHwAccel::TableWrite(const CommandRecorder& command, uint64_t address, const BlasRecord& record) {
	const uint32_t h = TableHash(address);
	for (uint32_t probe = 0; probe < 64u; probe++) {
		const uint32_t index = (h + probe) & (kTableEntries - 1u);
		if (g_table_keys[index] == 0 || g_table_keys[index] == address) {
			g_table_keys[index] = address;
			const uint32_t entry[8] = {static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u),
			                           static_cast<uint32_t>(record.as_address),
			                           static_cast<uint32_t>(record.as_address >> 32u), record.id, record.sig, record.topo, 0};
			command.updateBuffer(m_table.Handle(), uint64_t {index} * 32u, sizeof(entry), entry);
			command.updateBuffer(m_meta_base.Handle(), uint64_t {record.id} * 4u, 4, &record.meta_base);
			return;
		}
	}
	m_full = true; // the table is too crowded around this key
}

void RtHwAccel::Build(const CommandRecorder& command, uint64_t table, uint64_t frame, vk::Buffer pagetable) {
	if (table == 0 || !pagetable || (frame == m_last_frame && table == m_last_table)) {
		return;
	}
	m_last_frame = frame;
	m_last_table = table;
	// w41 test knob: KYTY_RT_HW_FREEZE=<n>: after n builds, record nothing more (the TLAS stays as
	// it was): splits the RT dispatch's GPU time between this builder and the trace itself.
	static const uint64_t freeze_after = [] {
		const char* v = KYTY_ENV("KYTY_RT_HW_FREEZE");
		return v != nullptr ? std::strtoull(v, nullptr, 10) : uint64_t {0};
	}();
	if (freeze_after != 0 && m_frames >= freeze_after) {
		if (m_frames == freeze_after) {
			std::fprintf(stderr, "[rt-hw] frozen after %llu builds (KYTY_RT_HW_FREEZE)\n",
			             static_cast<unsigned long long>(m_frames));
			m_frames++;
		}
		return;
	}
	auto&          device = m_graphics.device;
	const uint32_t ring   = static_cast<uint32_t>(m_frames % 4u);
	if (m_frames >= 4u) {
		ReadBack(command, ring);
	}
	command.resetQueryPool(m_stamps, ring * 5u, 5);
	command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, m_stamps, ring * 5u);
	m_stamp_open = true;
	auto& record = m_frame_records[m_frames % m_frame_records.size()];
	record.counted.clear();
	record.built.clear();
	record.geometries.clear();
	record.infos.clear();
	record.ranges.clear();

	// Everything before (the last frame's builds and reads included) is done with these buffers.
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
	                       vk::AccessFlagBits::eAccelerationStructureReadKHR |
	                       vk::AccessFlagBits::eAccelerationStructureWriteKHR | vk::AccessFlagBits::eTransferWrite |
	                       vk::AccessFlagBits::eTransferRead;
	before.dstAccessMask = vk::AccessFlagBits::eTransferWrite | vk::AccessFlagBits::eTransferRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 1,
	                        &before, 0, nullptr, 0, nullptr);
	const auto work = m_work.Handle();
	{
		// w43: the previous trace's counters (work words 12, 13), before they are zeroed.
		const vk::BufferCopy counters {48, uint64_t {ring} * kSlotWords * 4u + uint64_t {kSlotWords - 2u} * 4u, 8};
		command.copyBuffer(work, m_readback.Handle(), 1, &counters);
		vk::MemoryBarrier copied {};
		copied.srcAccessMask = vk::AccessFlagBits::eTransferRead;
		copied.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
		command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, 1,
		                        &copied, 0, nullptr, 0, nullptr);
	}
	command.fillBuffer(work, 0, uint64_t {W_HEADER_WORDS} * 4u, 0);
	command.fillBuffer(work, uint64_t {W_LOCKS} * 4u, uint64_t {kSlots} * 4u, 0);
	command.fillBuffer(work, uint64_t {W_WSET} * 4u, 8192u * 4u, 0);
	command.fillBuffer(work, uint64_t {W_COUNTS} * 4u, uint64_t {2u * kJobsPerKind + 32768u} * 4u, 0); // counts, live set
	command.fillBuffer(m_instances.Handle(), 0, m_instances.Size(), 0);

	// The jobs: BLASes to count, and BLASes (counted) to flatten and build.
	std::vector<uint32_t> jobs;
	const uint32_t count_jobs = static_cast<uint32_t>(std::min<size_t>(m_to_count.size(), kJobsPerKind));
	for (uint32_t j = 0; j < count_jobs; j++) {
		const auto w = m_to_count.front();
		m_to_count.pop_front();
		record.counted.push_back(w);
		jobs.insert(jobs.end(), {static_cast<uint32_t>(w.address), static_cast<uint32_t>(w.address >> 32u), w.root, 0u,
		                         0u, 0u, 0u, 0u});
	}
	jobs.resize(uint64_t {kJobsPerKind} * 8u, 0u);
	struct Planned {
		Wanted     w;
		BlasRecord rec;
		uint32_t   staging_base;
		uint64_t   scratch_size;
		vk::BuildAccelerationStructureFlagsKHR flags;
	};
	std::vector<Planned> planned;
	uint32_t             staging_used = 0;
	// w59: the BLASes the game refits, first: built from the game's BLAS as it is in this frame.
	for (const auto& [address, w]: m_dynamic) {
		if (w.count != 0 && !m_pending.contains(address)) {
			m_pending.insert(address);
			m_to_build.push_front(w);
		}
	}
	while (!m_to_build.empty() && planned.size() < kJobsPerKind && !m_full) {
		auto w = m_to_build.front();
		if (w.count > kStagingTriangles) {
			m_to_build.pop_front();
			m_pending.erase(w.address); // too big for one frame: left out
			continue;
		}
		if (staging_used + w.count > kStagingTriangles) {
			break;
		}
		m_to_build.pop_front();
		BlasRecord rec {};
		const auto existing = m_blas.find(w.address);
		vk::AccelerationStructureGeometryKHR geometry {};
		geometry.geometryType                    = vk::GeometryTypeKHR::eTriangles;
		geometry.flags                           = vk::GeometryFlagBitsKHR::eOpaque;
		geometry.geometry.triangles.sType        = vk::StructureType::eAccelerationStructureGeometryTrianglesDataKHR;
		geometry.geometry.triangles.vertexFormat = vk::Format::eR32G32B32Sfloat;
		geometry.geometry.triangles.vertexStride = 12;
		geometry.geometry.triangles.indexType    = vk::IndexType::eNoneKHR;
		vk::AccelerationStructureBuildGeometryInfoKHR info {};
		info.type          = vk::AccelerationStructureTypeKHR::eBottomLevel;
		// w140: an object rebuilt every frame is built the quick way.
		info.flags = m_dynamic.contains(w.address) ? vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild
		                                           : vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace;
		info.mode          = vk::BuildAccelerationStructureModeKHR::eBuild;
		info.geometryCount = 1;
		info.pGeometries   = &geometry;
		vk::AccelerationStructureBuildSizesInfoKHR sizes {};
		const uint32_t need = w.count;
		geometry.geometry.triangles.maxVertex = need * 3u - 1u;
		device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, &info, &need, &sizes);
		if (existing != m_blas.end() && existing->second.capacity >= w.count &&
		    existing->second.as_size >= sizes.accelerationStructureSize) {
			rec = existing->second; // rebuilt in place
		} else {
			const uint32_t capacity = w.count + w.count / 4u + 16u;
			geometry.geometry.triangles.maxVertex = capacity * 3u - 1u;
			device.getAccelerationStructureBuildSizesKHR(vk::AccelerationStructureBuildTypeKHR::eDevice, &info,
			                                             &capacity, &sizes);
			const uint64_t offset = (m_as_used + 255u) & ~uint64_t {255u};
			if (offset + sizes.accelerationStructureSize > kAsPool || m_meta_used + capacity > kMetaCapacity ||
			    m_next_id >= kTableEntries) {
				m_full = true;
				m_pending.erase(w.address);
				std::fprintf(stderr, "[rt-hw] BLAS pool full (%.0f MB, %u metas, %u ids): no more BLASes are built\n",
				             static_cast<double>(m_as_used) / 1048576.0, m_meta_used, m_next_id);
				break;
			}
			vk::AccelerationStructureCreateInfoKHR create {};
			create.buffer = m_as_pool->Handle();
			create.offset = offset;
			create.size   = sizes.accelerationStructureSize;
			create.type   = vk::AccelerationStructureTypeKHR::eBottomLevel;
			RequireVulkanSuccess(device.createAccelerationStructureKHR(&create, nullptr, &rec.as), "create RT BLAS");
			vk::AccelerationStructureDeviceAddressInfoKHR address_info {};
			address_info.accelerationStructure = rec.as;
			rec.as_address = device.getAccelerationStructureAddressKHR(&address_info);
			rec.as_size    = sizes.accelerationStructureSize;
			rec.capacity   = capacity;
			rec.meta_base  = m_meta_used;
			rec.id         = existing != m_blas.end() ? existing->second.id : m_next_id++;
			m_as_used      = offset + sizes.accelerationStructureSize;
			m_meta_used += capacity;
		}
		rec.sig   = w.sig;
		rec.topo  = w.topo;
		rec.count = w.count;
		const uint32_t j = static_cast<uint32_t>(planned.size());
		const uint32_t o = (kJobsPerKind + j) * 8u;
		jobs.resize(uint64_t {2u * kJobsPerKind} * 8u, 0u);
		const uint32_t job[8] = {static_cast<uint32_t>(w.address), static_cast<uint32_t>(w.address >> 32u), w.root, 0u,
		                         staging_used, rec.meta_base, w.count, 0u}; // room for what was counted
		std::copy(std::begin(job), std::end(job), jobs.begin() + o);
		planned.push_back({w, rec, staging_used, sizes.buildScratchSize, info.flags});
		record.built.push_back(w);
		staging_used += w.count;
	}
	jobs.resize(uint64_t {2u * kJobsPerKind} * 8u, 0u);
	const uint32_t build_jobs = static_cast<uint32_t>(planned.size());
	if (count_jobs != 0) {
		command.updateBuffer(m_jobs.Handle(), 0, uint64_t {count_jobs} * 32u, jobs.data());
	}
	if (build_jobs != 0) {
		command.updateBuffer(m_jobs.Handle(), uint64_t {kJobsPerKind} * 32u, uint64_t {build_jobs} * 32u,
		                     jobs.data() + kJobsPerKind * 8u);
		// A BLAS that shrank since it was counted: its unwritten triangles are NaN (no hit).
		command.fillBuffer(m_staging.Handle(), 0, uint64_t {staging_used} * 36u, 0x7fc00000u);
	}

	vk::MemoryBarrier filled {};
	filled.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	filled.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader, {}, 1,
	                        &filled, 0, nullptr, 0, nullptr);
	PushConstants push {table,
	                    m_work.BufferDeviceAddress(),
	                    m_staging.BufferDeviceAddress(),
	                    m_metas.BufferDeviceAddress(),
	                    m_instances.BufferDeviceAddress(),
	                    m_table.BufferDeviceAddress(),
	                    m_jobs.BufferDeviceAddress(),
	                    0,
	                    kInstanceMask,
	                    kMaxQueue,
	                    kMaxInstances,
	                    kTableEntries - 1u,
	                    0,
	                    kMaxWanted,
	                    0};
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_pipeline);
	const vk::DescriptorBufferInfo page_info {pagetable, 0, VK_WHOLE_SIZE};
	vk::WriteDescriptorSet         page_write {};
	page_write.dstBinding      = 0;
	page_write.descriptorCount = 1;
	page_write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	page_write.pBufferInfo     = &page_info;
	command.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, m_layout, 0, 1, &page_write);
	const auto pass = [&](uint32_t mode, uint32_t groups, uint32_t job_count, uint32_t job_offset) {
		push.mode       = mode;
		push.job_count  = job_count;
		push.job_offset = job_offset;
		command.pushConstants(m_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
		command.dispatch(groups, 1, 1);
		vk::MemoryBarrier done {};
		done.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
		done.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
		command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eComputeShader,
		                        {}, 1, &done, 0, nullptr, 0, nullptr);
	};
	pass(0, 1, 0, 0);
	pass(2, kMaxInstances / 256u, 0, 0);
	if (count_jobs != 0) {
		pass(3, count_jobs, count_jobs, 0);
	}
	if (build_jobs != 0) {
		pass(4, build_jobs, build_jobs, kJobsPerKind);
	}

	vk::MemoryBarrier written {};
	written.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	written.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eAccelerationStructureReadKHR |
	                        vk::AccessFlagBits::eTransferRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                        vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR |
	                            vk::PipelineStageFlagBits::eTransfer,
	                        {}, 1, &written, 0, nullptr, 0, nullptr);
	// The readback: counters, wanted list, counts.
	const uint64_t slot = uint64_t {ring} * kSlotWords * 4u;
	const vk::BufferCopy copies[3] = {
	    {0, slot, uint64_t {W_HEADER_WORDS} * 4u},
	    {uint64_t {W_WLIST} * 4u, slot + uint64_t {W_HEADER_WORDS} * 4u, uint64_t {kMaxWanted} * 32u},
	    {uint64_t {W_COUNTS} * 4u, slot + uint64_t {W_HEADER_WORDS + kMaxWanted * 8u} * 4u, uint64_t {2u * kJobsPerKind} * 4u}};
	command.copyBuffer(work, m_readback.Handle(), 3, copies);

	command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, m_stamps, ring * 5u + 1u);
	// The BLAS builds (w140: side by side, each in its own part of the scratch), then the table entries for the next frames.
	record.geometries.resize(planned.size());
	record.infos.resize(planned.size());
	record.ranges.resize(planned.size());
	const uint64_t scratch = (m_scratch->BufferDeviceAddress() + 255u) & ~uint64_t {255u};
	const uint64_t scratch_room = m_scratch_size - 256u;
	uint64_t       scratch_used = 0;
	size_t         batch_first  = 0;
	const auto     flush        = [&](size_t end) {
		if (end == batch_first) {
			return;
		}
		command.buildAccelerationStructuresKHR(static_cast<uint32_t>(end - batch_first), &record.infos[batch_first],
		                                       &record.ranges[batch_first]);
		vk::MemoryBarrier built {};
		built.srcAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR;
		built.dstAccessMask = vk::AccessFlagBits::eAccelerationStructureReadKHR | vk::AccessFlagBits::eAccelerationStructureWriteKHR;
		command.pipelineBarrier(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
		                        vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR, {}, 1, &built, 0, nullptr, 0,
		                        nullptr);
		batch_first  = end;
		scratch_used = 0;
	};
	for (size_t i = 0; i < planned.size(); i++) {
		const auto& p  = planned[i];
		const uint64_t scratch_size = (p.scratch_size + 255u) & ~uint64_t {255u};
		if (scratch_used + scratch_size > scratch_room) {
			flush(i);
		}
		auto&       g  = record.geometries[i];
		g.geometryType = vk::GeometryTypeKHR::eTriangles;
		g.flags        = vk::GeometryFlagBitsKHR::eOpaque;
		auto& t        = g.geometry.triangles;
		t.sType        = vk::StructureType::eAccelerationStructureGeometryTrianglesDataKHR;
		t.vertexFormat = vk::Format::eR32G32B32Sfloat;
		t.vertexData.deviceAddress = m_staging.BufferDeviceAddress() + uint64_t {p.staging_base} * 36u;
		t.vertexStride = 12;
		t.maxVertex    = p.w.count * 3u - 1u;
		t.indexType    = vk::IndexType::eNoneKHR;
		auto& info                     = record.infos[i];
		info.type                      = vk::AccelerationStructureTypeKHR::eBottomLevel;
		info.flags                     = p.flags;
		info.mode                      = vk::BuildAccelerationStructureModeKHR::eBuild;
		info.geometryCount             = 1;
		info.pGeometries               = &g;
		info.dstAccelerationStructure  = p.rec.as;
		info.scratchData.deviceAddress = scratch + scratch_used;
		scratch_used += scratch_size;
		record.ranges[i].primitiveCount = p.w.count;
		m_blas[p.w.address] = p.rec;
		m_pending.erase(p.w.address);
		m_built_total++;
		m_triangles_total += p.w.count;
	}
	flush(planned.size());
	command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, m_stamps, ring * 5u + 2u);
	// The TLAS from this frame's instances (the BLASes it names were built in earlier frames).
	command.buildAccelerationStructureKHR(&m_tlas_info, &m_tlas_range);
	vk::MemoryBarrier tlas_built {};
	tlas_built.srcAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR;
	tlas_built.dstAccessMask = vk::AccessFlagBits::eAccelerationStructureReadKHR | vk::AccessFlagBits::eShaderRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
	                        vk::PipelineStageFlagBits::eRayTracingShaderKHR | vk::PipelineStageFlagBits::eComputeShader |
	                            vk::PipelineStageFlagBits::eTransfer,
	                        {}, 1, &tlas_built, 0, nullptr, 0, nullptr);
	for (const auto& p: planned) {
		TableWrite(command, p.w.address, p.rec);
	}
	command.writeTimestamp(vk::PipelineStageFlagBits::eAllCommands, m_stamps, ring * 5u + 3u);
	if (m_frames == 0) {
		std::fprintf(stderr, "[rt-hw] first frame recorded (frame %llu)\n", static_cast<unsigned long long>(frame));
	}
	m_frames++;
}

} // namespace Libs::Graphics
