#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTHWACCEL_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTHWACCEL_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include <array>
#include <deque>
#include <atomic>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <vulkan/vulkan.hpp>

namespace Libs::Graphics {

class CommandRecorder;
class CommandScheduler;
struct GraphicContext;

// w61: ray-generation invocations launched (host-known widths), and launches whose size the GPU
// computes (traceRaysIndirect), for the [rt-hw] report.
inline std::atomic<uint64_t> g_rt_hw_launched {0};
inline std::atomic<uint64_t> g_rt_hw_indirect_launches {0};

// Hardware ray tracing for the RT reflection shader (docs/hw_rt_plan.md, KYTY_RT_HW), v2: one Vulkan
// BLAS per guest (Sony PSR_BVHL) BLAS, built once and kept (rebuilt when the game rebuilds it: its root
// bounds change), and each frame a TLAS whose instances the GPU writes from the game's TLAS
// (rt_bvh_flatten.comp). The GPU reports the BLASes it lacks; the host has them counted, then
// flattened and built, a few frames later.
class RtHwAccel {
public:
	RtHwAccel(GraphicContext& graphics, CommandScheduler& scheduler);
	~RtHwAccel();
	KYTY_CLASS_NO_COPY(RtHwAccel);

	// KYTY_RT_HW (or KYTY_RT_HW_BUILD for the builder alone).
	[[nodiscard]] static bool Enabled();
	// The one builder (made on first use on the GPU thread).
	[[nodiscard]] static RtHwAccel& Get(GraphicContext& graphics, CommandScheduler& scheduler);

	// Records the frame's work for the RT shader whose user-data table is at `table` (guest), outside
	// a render pass (binds a compute pipeline). Once per frame.
	void Build(const CommandRecorder& command, uint64_t table, uint64_t frame, vk::Buffer pagetable);
	// w44: a GPU timestamp after the trace that follows Build (the report splits builder / trace time).
	void AfterTrace(const CommandRecorder& command);

private:
	struct BlasRecord {
		uint32_t                     id       = 0;
		uint32_t                     sig      = 0;
		uint32_t                     topo     = 0;
		uint32_t                     count    = 0;
		uint32_t                     capacity = 0; // triangles the AS and the meta range have room for
		uint32_t                     meta_base = 0;
		uint32_t                     refits    = 0; // w59: times the game refit it (same topology, new bounds)
		vk::AccelerationStructureKHR as       = nullptr;
		vk::DeviceAddress            as_address = 0;
		uint64_t                     as_size    = 0;
	};
	struct Wanted {
		uint64_t address;
		uint32_t root;
		uint32_t sig;
		uint32_t count;
		uint32_t topo; // the root's child pointers (the table's validity key)
	};
	// What a frame recorded that the host reads back later, and what its recorded builds point at.
	struct FrameRecord {
		std::vector<Wanted>                                       counted; // job j = count job j
		std::vector<Wanted>                                       built;   // job j = flatten job j
		std::vector<vk::AccelerationStructureGeometryKHR>          geometries;
		std::vector<vk::AccelerationStructureBuildGeometryInfoKHR> infos;
		std::vector<vk::AccelerationStructureBuildRangeInfoKHR>    ranges;
	};

	void ReadBack(const CommandRecorder& command, uint32_t ring);
	void TableWrite(const CommandRecorder& command, uint64_t address, const BlasRecord& record);
	void Report(const uint32_t* header);

	GraphicContext&   m_graphics;
	CommandScheduler& m_scheduler;
	Buffer            m_work;
	Buffer            m_staging;     // triangles being built this frame (object space)
	Buffer            m_metas;       // (node, leaf) per triangle, in each BLAS's range
	Buffer            m_meta_base;   // a BLAS id's first meta
	Buffer            m_table;       // the GPU's BLAS table (8 uints per entry)
	Buffer            m_jobs;
	Buffer            m_instances;   // the TLAS's instances, written by the GPU
	Buffer            m_readback;    // 4 frames of counters, wanted lists and counts
	std::unique_ptr<Buffer>        m_as_pool;
	std::unique_ptr<Buffer>        m_tlas_storage;
	std::unique_ptr<Buffer>        m_scratch;
	vk::AccelerationStructureKHR   m_tlas = nullptr;
	vk::DescriptorSetLayout        m_set_layout = nullptr;
	vk::PipelineLayout             m_layout     = nullptr;
	vk::Pipeline                   m_pipeline   = nullptr;
	vk::AccelerationStructureGeometryKHR          m_tlas_geometry {};
	vk::AccelerationStructureBuildGeometryInfoKHR m_tlas_info {};
	vk::AccelerationStructureBuildRangeInfoKHR    m_tlas_range {};
	uint64_t m_scratch_size = 0;
	std::unordered_map<uint64_t, BlasRecord> m_blas;
	std::unordered_set<uint64_t>             m_pending; // counted or being built
	// w59: BLASes the game refits (skinned meshes: Wolverine): rebuilt from the game's BLAS in every
	// frame that uses them, before that frame's trace, not frames after the GPU reported them stale
	// (rays hit a copy in an old pose and place, shaded black: Mac's mirror, 12-14).
	std::unordered_map<uint64_t, Wanted>     m_dynamic;
	std::deque<Wanted>                       m_to_count;
	std::deque<Wanted>                       m_to_build;
	std::array<FrameRecord, 8>               m_frame_records;
	uint64_t m_as_used    = 0;
	uint32_t m_meta_used  = 0;
	uint32_t m_next_id    = 0;
	uint64_t m_frames     = 0;
	uint64_t m_last_frame = ~uint64_t {0};
	uint64_t m_last_table = 0;
	uint64_t m_built_total = 0;
	uint64_t m_triangles_total = 0;
	uint64_t m_dropped_total   = 0;
	vk::QueryPool m_stamps = nullptr; // 4 rings x 5: Build start, walked, objects built, Build end, after the trace
	bool          m_stamp_open = false;
	double        m_build_ms = 0, m_trace_ms = 0;
	double        m_part_ms[3] = {}; // w140: walk and flatten, objects' builds, the scene's build
	bool     m_full = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTHWACCEL_H_
