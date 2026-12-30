#include "graphics/host_gpu/renderer/segRun.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/applyStats.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderStats.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <bit>
#include <cstring>
namespace Libs::Graphics {

CommandBuffer::CommandBuffer(CommandScheduler& scheduler)
    : m_context(scheduler.Context()), m_graphics(scheduler.Graphics()), m_scheduler(scheduler) {}

bool CommandBuffer::IsInvalid() const {
	return !m_open && !CommandScheduler::InWorkerSegment(); // w12b: a worker segment is always open
}

namespace {
thread_local RenderState t_async_render_state {}; // w12b: the async thread's own pass (stream mode)
} // namespace

vk::CommandBuffer CommandBuffer::Handle() const {
	EXIT_IF(IsInvalid());
	if (m_scheduler.Threaded()) {
		// Recording directly: the recording thread must have run everything queued first.
		return m_scheduler.DrainRecording();
	}
	return m_buffer;
}

CommandRecorder CommandBuffer::Recorder() const {
	EXIT_IF(IsInvalid());
	return m_scheduler.Threaded() ? CommandRecorder(m_scheduler, nullptr) : CommandRecorder(m_buffer);
}

void CommandBuffer::Begin() {
	EXIT_IF(m_rendering || IsInvalid());
	auto buffer = Handle();

	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;

	auto result = buffer.begin(&begin_info);

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::End() const {
	EndRendering();
	if (m_scheduler.Threaded()) {
		// The recording thread ends it before submitting (CommandScheduler::Submit).
		return;
	}
	auto buffer = Handle();

	auto result = buffer.end();

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::SetDebugInfo(uint32_t op, uint64_t submit_id, uint32_t arg0, uint32_t arg1,
                                 uint32_t arg2, uint32_t arg3, uint64_t arg4) {
	m_debug_op        = op;
	m_debug_submit_id = submit_id;
	m_debug_arg0      = arg0;
	m_debug_arg1      = arg1;
	m_debug_arg2      = arg2;
	m_debug_arg3      = arg3;
	m_debug_arg4      = arg4;
	if (m_graphics.diagnostic_checkpoints_enabled && !IsInvalid()) {
		const auto* marker = RecordDiagnosticCheckpoint({.op        = op,
		                                                 .submit_id = submit_id,
		                                                 .arg0      = arg0,
		                                                 .arg1      = arg1,
		                                                 .arg2      = arg2,
		                                                 .arg3      = arg3,
		                                                 .arg4      = arg4});
		if (marker != nullptr) {
			Recorder().setCheckpointNV(marker);
		}
	}
}

void CommandBuffer::BeginRendering(const RenderState& state) const {
	const bool   own           = AsyncStream::OnThisThread(); // w12b
	bool&        rendering     = own ? AsyncStream::t_rendering : m_rendering;
	RenderState& render_state  = own ? t_async_render_state : m_render_state;
	if (rendering && render_state == state) {
		ApplyStats::Note(ApplyStats::RenderingKept);
		return;
	}
	EXIT_IF(state.width == 0 || state.height == 0 || state.num_layers == 0 ||
	        state.num_color_attachments > RENDER_COLOR_ATTACHMENTS_MAX);
	EndRendering();

	std::array<vk::RenderingAttachmentInfo, RENDER_COLOR_ATTACHMENTS_MAX> colors {};
	for (uint32_t i = 0; i < state.num_color_attachments; i++) {
		const auto& attachment = state.color_attachments[i];
		colors[i].imageView    = attachment.image_view;
		colors[i].imageLayout  = attachment.image_layout;
		colors[i].loadOp =
		    attachment.is_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
		colors[i].storeOp                 = vk::AttachmentStoreOp::eStore;
		colors[i].clearValue.color.uint32 = attachment.clear_value;
	}

	const auto&                 depth_stencil = state.depth_stencil_attachment;
	vk::RenderingAttachmentInfo depth {};
	depth.imageView   = depth_stencil.image_view;
	depth.imageLayout = depth_stencil.image_layout;
	depth.loadOp =
	    depth_stencil.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	depth.storeOp                       = vk::AttachmentStoreOp::eStore;
	depth.clearValue.depthStencil.depth = std::bit_cast<float>(depth_stencil.clear_value[0]);

	vk::RenderingAttachmentInfo stencil {};
	stencil.imageView   = depth_stencil.image_view;
	stencil.imageLayout = depth_stencil.image_layout;
	stencil.loadOp =
	    depth_stencil.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	stencil.storeOp                         = vk::AttachmentStoreOp::eStore;
	stencil.clearValue.depthStencil.stencil = depth_stencil.clear_value[1];

	vk::RenderingInfo rendering_info {};
	rendering_info.renderArea.extent    = {state.width, state.height};
	rendering_info.layerCount           = state.num_layers;
	rendering_info.colorAttachmentCount = state.num_color_attachments;
	rendering_info.pColorAttachments    = colors.data();
	rendering_info.pDepthAttachment     = depth_stencil.has_depth ? &depth : nullptr;
	rendering_info.pStencilAttachment   = depth_stencil.has_stencil ? &stencil : nullptr;
	Recorder().beginRendering(rendering_info);
	if (RenderStats::Enabled()) {
		RenderStats::NoteBegin(this, state);
	}
	render_state = state;
	rendering    = true;
}

void CommandBuffer::EndRendering(std::source_location site) const {
	// w12: the graphics thread's pass is not the async thread's to end; w12b: its own pass is.
	const bool   own          = AsyncStream::OnThisThread() && !AsyncStream::t_bypass;
	bool&        rendering    = own ? AsyncStream::t_rendering : m_rendering;
	RenderState& render_state = own ? t_async_render_state : m_render_state;
	if (!rendering) {
		return;
	}
	if (!own && CommandScheduler::InWorkerSegment()) {
		return; // w10b: a worker segment never ends a pass; its owner ends it before the splice
	}
	Recorder().endRendering(site);
	++SegRun::t_render_ends; // KYTY_SEG_RUN (w09)
	if (RenderStats::Enabled()) {
		RenderStats::NoteEnd(this, render_state, site);
	}
	rendering    = false;
	render_state = {};
	if (!AsyncStream::OnThisThread() && m_scheduler.HasAsyncPending()) {
		m_scheduler.SplicePendingAsync(); // w12: the pass is closed: the async segments go in now
	}
}

} // namespace Libs::Graphics
