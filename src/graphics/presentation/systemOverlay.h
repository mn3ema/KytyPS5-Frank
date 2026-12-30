#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_SYSTEMOVERLAY_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_SYSTEMOVERLAY_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>

union SDL_Event;
struct SDL_Window;

namespace Libs::Graphics {

struct GraphicContext;

struct SystemOverlayVisualState {
	bool     active;   // something is drawn over the game
	uint64_t revision;
	// Something changes on its own (dialogs, IME, the trophy toast, the compile progress): the
	// presenter repeats the last frame at each vblank. A static panel (the shader count) only
	// needs a repeat when its revision changes.
	bool     animating = true;
};

void                     InitializeSystemOverlayInput(SDL_Window* window);
void                     ShutdownSystemOverlayInput();
bool                     ProcessSystemOverlayInput(const SDL_Event& event);
SystemOverlayVisualState GetSystemOverlayVisualState() noexcept;
void                     NotifyTrophyUnlocked(std::string_view name, int32_t grade,
                                              std::span<const std::byte> icon_png);
// v0.5 FG (Mac 11-24): "Frame generation: ON/OFF - F8" in a corner for `seconds`. It also stays by
// itself on the title screen (the startup preparation done) until the player loads a save or starts
// a new game (Common::GameStarted), when frame generation can run.
void                     ShowFrameGenerationHint(bool on, int seconds);
// w203: F6, the options (frame generation, ray tracing, this one) shown on screen or hidden. Returns the new state.
bool                     ToggleOptionsShown();

class SystemOverlay final {
public:
	explicit SystemOverlay(GraphicContext& graphics);
	~SystemOverlay();
	KYTY_CLASS_NO_COPY(SystemOverlay);

	[[nodiscard]] bool PrepareFrame(vk::Extent2D extent, vk::Format format, uint32_t image_count);
	void               Record(vk::CommandBuffer command, vk::ImageView target);
	void               ReleaseVulkan();

private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_SYSTEMOVERLAY_H_
