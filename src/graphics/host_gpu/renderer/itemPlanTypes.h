#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_ITEMPLANTYPES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_ITEMPLANTYPES_H_

// R2 item plans (itemPlan.h): the plan types, kept light so DrawPrep's StageResult can hold a plan.

#include "common/slotVector.h"
#include "graphics/host_gpu/renderer/cache/imagePeek.h"

#include <vector>

namespace Libs::Graphics::ItemPlan {

struct PlannedImage {
	// One lookup per FindImage call ResolveStageTexture makes (2 for a dynamic class/3D binding: the
	// real view, then the null image of the other class). count 0: not plannable.
	int            count = 0;
	int            kind[2] {-1, -1}; // TextureCache::PeekImageShared's answer (3: found)
	Common::SlotId id[2] {};
	ImagePeek::Token token[2] {}; // v517: what each lookup depended on
};

struct PlannedBuffer {
	uint64_t       address = 0, size = 0;
	int            kind = -1; // -1 no buffer (as FindBuffers' empty source), 0 not found, 3 found, -2 unknown
	Common::SlotId id {};
};

struct StagePlan {
	const void*                program = nullptr; // the CompiledShaderInfo the plan was made for
	std::vector<PlannedImage>  images;
	std::vector<PlannedBuffer> buffers; // FindBuffers' sources, in its order
	uint64_t                   buffer_epoch = 0; // BufferPeek::Epoch() before the buffer peeks
	void                       Clear() {
		program      = nullptr;
		buffer_epoch = 0;
		images.clear();
		buffers.clear();
	}
};

} // namespace Libs::Graphics::ItemPlan

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_ITEMPLANTYPES_H_ */
