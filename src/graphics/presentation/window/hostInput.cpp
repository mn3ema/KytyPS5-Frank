#include "graphics/presentation/window/hostInput.h"

#include <SDL3/SDL.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "libs/controller.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace Libs::Graphics {

namespace {

struct ControlInfo {
	std::string_view name;
	uint32_t         button   = 0;
	Controller::Axis axis     = Controller::Axis::AxisMax;
	bool             positive = false;
	float            touch_x  = 0.0f;

	Controller::Setting setting {};
};

static constexpr std::array CONTROL_INFO = {
    ControlInfo {"L3", Controller::PAD_BUTTON_L3},
    ControlInfo {"R3", Controller::PAD_BUTTON_R3},
    ControlInfo {"Options", Controller::PAD_BUTTON_OPTIONS},
    ControlInfo {"Up", Controller::PAD_BUTTON_UP},
    ControlInfo {"Right", Controller::PAD_BUTTON_RIGHT},
    ControlInfo {"Down", Controller::PAD_BUTTON_DOWN},
    ControlInfo {"Left", Controller::PAD_BUTTON_LEFT},
    ControlInfo {"L2", Controller::PAD_BUTTON_L2},
    ControlInfo {"R2", Controller::PAD_BUTTON_R2},
    ControlInfo {"L1", Controller::PAD_BUTTON_L1},
    ControlInfo {"R1", Controller::PAD_BUTTON_R1},
    ControlInfo {"Triangle", Controller::PAD_BUTTON_TRIANGLE},
    ControlInfo {"Circle", Controller::PAD_BUTTON_CIRCLE},
    ControlInfo {"Cross", Controller::PAD_BUTTON_CROSS},
    ControlInfo {"Square", Controller::PAD_BUTTON_SQUARE},
    ControlInfo {"TouchPad", Controller::PAD_BUTTON_TOUCH_PAD, Controller::Axis::AxisMax, false,
                 0.25f},
    ControlInfo {"TouchPadRight", Controller::PAD_BUTTON_TOUCH_PAD, Controller::Axis::AxisMax,
                 false, 0.75f},
    ControlInfo {"LeftStickLeft", 0, Controller::Axis::LeftX, false},
    ControlInfo {"LeftStickRight", 0, Controller::Axis::LeftX, true},
    ControlInfo {"LeftStickUp", 0, Controller::Axis::LeftY, false},
    ControlInfo {"LeftStickDown", 0, Controller::Axis::LeftY, true},
    ControlInfo {"RightStickLeft", 0, Controller::Axis::RightX, false},
    ControlInfo {"RightStickRight", 0, Controller::Axis::RightX, true},
    ControlInfo {"RightStickUp", 0, Controller::Axis::RightY, false},
    ControlInfo {"RightStickDown", 0, Controller::Axis::RightY, true},
    ControlInfo {.name = "SpeakerVolume", .setting = Controller::Setting::SpeakerVolume},
    ControlInfo {.name = "VibrationIntensity", .setting = Controller::Setting::VibrationIntensity},
    ControlInfo {.name    = "TriggerEffectIntensity",
                 .setting = Controller::Setting::TriggerEffectIntensity},
};

constexpr std::size_t INVALID_CONTROL = CONTROL_INFO.size();

struct Binding {
	SDL_Keycode key          = SDLK_UNKNOWN;
	uint8_t     mouse_button = 0;
	std::size_t control      = INVALID_CONTROL;
};

constexpr int              MOUSE_POLL_INTERVAL_MS = 33;
constexpr uint64_t         CURSOR_IDLE_HIDE_MS    = 2000;
constexpr std::string_view MOUSE_SENSITIVITY      = "MouseSensitivity=";

struct MouseJoystickState {
	bool     enabled   = false;
	bool     output    = false;
	uint64_t next_poll = 0;
};

MouseJoystickState g_mouse;
SDL_Window*        g_mouse_window   = nullptr;
uint64_t           g_cursor_hide_at = 0;

#ifdef _WIN32
UINT g_diagnostic_key_message = 0;

bool SDLCALL DiagnosticInputMessage(void* userdata, MSG* message) {
	auto* window = static_cast<SDL_Window*>(userdata);
	const auto hwnd = static_cast<HWND>(SDL_GetPointerProperty(
	    SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
	if (message->message != g_diagnostic_key_message || message->hwnd != hwnd) {
		return true;
	}
	if (message->lParam != 0 && message->lParam != 1) {
		return false;
	}
	SDL_Event event {};
	event.type = message->lParam != 0 ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
	event.key.windowID = SDL_GetWindowID(window);
	event.key.key = static_cast<SDL_Keycode>(message->wParam);
	event.key.scancode = SDL_GetScancodeFromKey(event.key.key, nullptr);
	event.key.down = message->lParam != 0;
	SDL_PushEvent(&event);
	return false;
}
#endif


std::size_t ControlFromName(std::string_view name) {
	const auto info = std::find_if(CONTROL_INFO.begin(), CONTROL_INFO.end(),
	                               [name](const auto& item) { return item.name == name; });
	return static_cast<std::size_t>(std::distance(CONTROL_INFO.begin(), info));
}

SDL_Keycode NormalizeKey(SDL_Keycode key) {
	switch (key) {
		case SDLK_RSHIFT: return SDLK_LSHIFT;
		case SDLK_RCTRL: return SDLK_LCTRL;
		case SDLK_RALT: return SDLK_LALT;
		case SDLK_RGUI: return SDLK_LGUI;
		default: return key;
	}
}

uint8_t MouseButtonFromName(std::string_view name) {
	static constexpr std::array buttons = {
	    std::pair {std::string_view("Mouse:Left"), uint8_t {SDL_BUTTON_LEFT}},
	    std::pair {std::string_view("Mouse:Middle"), uint8_t {SDL_BUTTON_MIDDLE}},
	    std::pair {std::string_view("Mouse:Right"), uint8_t {SDL_BUTTON_RIGHT}},
	    std::pair {std::string_view("Mouse:X1"), uint8_t {SDL_BUTTON_X1}},
	    std::pair {std::string_view("Mouse:X2"), uint8_t {SDL_BUTTON_X2}},
	};

	const auto button = std::find_if(buttons.begin(), buttons.end(),
	                                 [name](const auto& item) { return item.first == name; });
	return button != buttons.end() ? button->second : 0;
}

bool Conflicts(const Binding& first, const Binding& second) {
	return first.control == second.control ||
	       (first.key != SDLK_UNKNOWN && first.key == second.key) ||
	       (first.mouse_button != 0 && first.mouse_button == second.mouse_button);
}

class InputMap {
public:
	InputMap() {
		for (const auto& value: Config::GetKeymap()) {
			const std::string_view entry = value;
			if (entry.starts_with(MOUSE_SENSITIVITY)) {
				const float sensitivity =
				    std::strtof(value.c_str() + MOUSE_SENSITIVITY.size(), nullptr);
				m_mouse_sensitivity =
				    std::clamp(std::isfinite(sensitivity) ? sensitivity : 1.0f, 0.1f, 5.0f);
				continue;
			}
			const auto split = entry.find('=');

			Binding binding;
			if (split != std::string_view::npos) {
				binding.control       = ControlFromName(entry.substr(0, split));
				const auto host_input = entry.substr(split + 1);
				binding.mouse_button  = MouseButtonFromName(host_input);
				if (binding.mouse_button == 0) {
					binding.key = NormalizeKey(SDL_GetKeyFromName(std::string(host_input).c_str()));
				}
			}

			const bool reserved = binding.key == SDLK_ESCAPE || binding.key == SDLK_F1 ||
			                      binding.key == SDLK_F7 || binding.key == SDLK_F11;
			if (binding.control == INVALID_CONTROL || reserved ||
			    (binding.key == SDLK_UNKNOWN && binding.mouse_button == 0)) {
				EXIT("Invalid input mapping: %s\n", value.c_str());
			}
			Add(binding);
		}
	}
	[[nodiscard]] bool  Custom() const { return m_size != 0; }
	[[nodiscard]] float MouseSensitivity() const { return m_mouse_sensitivity; }

	[[nodiscard]] std::size_t FindKey(int key_code) const {
		key_code = NormalizeKey(static_cast<SDL_Keycode>(key_code));
		const auto binding =
		    std::find_if(m_bindings.begin(), m_bindings.begin() + m_size,
		                 [key_code](const auto& item) { return item.key == key_code; });
		return binding != m_bindings.begin() + m_size ? binding->control : INVALID_CONTROL;
	}

	[[nodiscard]] std::size_t FindMouseButton(uint8_t mouse_button) const {
		const auto binding = std::find_if(
		    m_bindings.begin(), m_bindings.begin() + m_size,
		    [mouse_button](const auto& item) { return item.mouse_button == mouse_button; });
		return binding != m_bindings.begin() + m_size ? binding->control : INVALID_CONTROL;
	}

private:
	void Add(const Binding& binding) {
		for (std::size_t index = 0; index < m_size;) {
			if (Conflicts(m_bindings[index], binding)) {
				m_bindings[index] = m_bindings[--m_size];
			} else {
				index++;
			}
		}
		EXIT_IF(m_size >= m_bindings.size());
		m_bindings[m_size++] = binding;
	}

	std::array<Binding, CONTROL_INFO.size()> m_bindings {};
	std::size_t                              m_size              = 0;
	float                                    m_mouse_sensitivity = 1.0f;
};

const InputMap& GetInputMap() {
	static const InputMap map;
	return map;
}

void SetButton(uint32_t button, bool down) {
	if (button == Controller::PAD_BUTTON_L2) {
		Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, Controller::Axis::TriggerLeft,
		                    down ? 255 : 0);
	} else if (button == Controller::PAD_BUTTON_R2) {
		Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, Controller::Axis::TriggerRight,
		                    down ? 255 : 0);
	} else if (button != 0) {
		Controller::SetButton(Controller::HOST_INPUT_CONTROLLER_ID, button, down);
	}
}

void SetTouchPad(float x, bool down) {
	Controller::SetTouchPad(Controller::HOST_INPUT_CONTROLLER_ID, 0, down, x, 0.5f);
}

uint32_t DefaultKeyboardButton(int key_code) {
	switch (NormalizeKey(static_cast<SDL_Keycode>(key_code))) {
		case SDLK_UP: return Controller::PAD_BUTTON_UP;
		case SDLK_LEFT: return Controller::PAD_BUTTON_LEFT;
		case SDLK_DOWN: return Controller::PAD_BUTTON_DOWN;
		case SDLK_RIGHT: return Controller::PAD_BUTTON_RIGHT;
		case SDLK_J: return Controller::PAD_BUTTON_CROSS;
		case SDLK_I: return Controller::PAD_BUTTON_TRIANGLE;
		case SDLK_K: return Controller::PAD_BUTTON_SQUARE;
		case SDLK_L: return Controller::PAD_BUTTON_CIRCLE;
		case SDLK_Q: return Controller::PAD_BUTTON_L1;
		case SDLK_E: return Controller::PAD_BUTTON_R1;
		case SDLK_Z: return Controller::PAD_BUTTON_L2;
		case SDLK_C: return Controller::PAD_BUTTON_R2;
		case SDLK_LSHIFT: return Controller::PAD_BUTTON_L3;
		case SDLK_LCTRL: return Controller::PAD_BUTTON_R3;
		case SDLK_RETURN:
		case SDLK_RETURN2: return Controller::PAD_BUTTON_OPTIONS;
		default: return 0;
	}
}

struct StickKeys {
	bool left  = false;
	bool right = false;
	bool up    = false;
	bool down  = false;
};

void SetStickAxis(Controller::Axis axis, bool negative, bool positive) {
	int value = 128;
	if (negative && !positive) {
		value = 0;
	} else if (positive && !negative) {
		value = 255;
	}
	Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, axis, value);
}

void CycleSettingOnPress(Controller::Setting setting, bool down) {
	if (down) {
		Controller::CycleSetting(setting);
	}
}

void SetControl(std::size_t control, bool down) {
	if (control == INVALID_CONTROL) {
		return;
	}

	const auto& info = CONTROL_INFO[control];
	if (info.button == Controller::PAD_BUTTON_TOUCH_PAD) {
		SetTouchPad(info.touch_x, down);
		return;
	}
	if (info.button != 0) {
		SetButton(info.button, down);
		return;
	}
	if (info.axis == Controller::Axis::AxisMax) {
		CycleSettingOnPress(info.setting, down);
		return;
	}

	struct AxisKeys {
		bool negative = false;
		bool positive = false;
	};
	static std::array<AxisKeys, 4> axes;

	const auto axis = static_cast<std::size_t>(info.axis);
	EXIT_IF(axis >= axes.size());
	if (info.positive) {
		axes[axis].positive = down;
	} else {
		axes[axis].negative = down;
	}
	SetStickAxis(info.axis, axes[axis].negative, axes[axis].positive);
}

void DefaultKeyboardInput(int key_code, bool down) {
	static StickKeys left;
	static StickKeys right;

	switch (NormalizeKey(static_cast<SDL_Keycode>(key_code))) {
		case SDLK_BACKSPACE: SetTouchPad(0.25f, down); return;
		case SDLK_TAB: SetTouchPad(0.75f, down); return;
		case SDLK_1: CycleSettingOnPress(Controller::Setting::SpeakerVolume, down); return;
		case SDLK_2: CycleSettingOnPress(Controller::Setting::VibrationIntensity, down); return;
		case SDLK_3: CycleSettingOnPress(Controller::Setting::TriggerEffectIntensity, down); return;
		case SDLK_A:
			left.left = down;
			SetStickAxis(Controller::Axis::LeftX, left.left, left.right);
			return;
		case SDLK_D:
			left.right = down;
			SetStickAxis(Controller::Axis::LeftX, left.left, left.right);
			return;
		case SDLK_W:
			left.up = down;
			SetStickAxis(Controller::Axis::LeftY, left.up, left.down);
			return;
		case SDLK_S:
			left.down = down;
			SetStickAxis(Controller::Axis::LeftY, left.up, left.down);
			return;
		case SDLK_F:
			right.left = down;
			SetStickAxis(Controller::Axis::RightX, right.left, right.right);
			return;
		case SDLK_H:
			right.right = down;
			SetStickAxis(Controller::Axis::RightX, right.left, right.right);
			return;
		case SDLK_T:
			right.up = down;
			SetStickAxis(Controller::Axis::RightY, right.up, right.down);
			return;
		case SDLK_G:
			right.down = down;
			SetStickAxis(Controller::Axis::RightY, right.up, right.down);
			return;
		default: SetButton(DefaultKeyboardButton(key_code), down); return;
	}
}

// KYTY_AUTO_INPUT="<seconds>:<button>[*<count>],...": scripted pad presses for unattended test
// runs (getting from the title screen into a save without anyone at the keyboard). Seconds count
// from the game's first presented frame (after a startup precompile wait, so the same script
// fits a start with or without one); each press holds the button 150 ms, repeated presses 600 ms
// apart.
// Buttons: cross, circle, square, triangle, up, down, left, right, options, l1, r1, l2, r2, l3, r3,
// touchpad. Buttons joined with '+' are pressed together ("50:l2+square"), and "~<ms>" holds them
// that long instead of 150 ms ("50:l2+square~400"). The right stick (camera): rleft, rright,
// held a second per count ("100:rright*2" turns for 2 s); the left stick (movement): lup, ldown,
// lleft, lright, held the same way.
static std::atomic<bool> g_guest_flipped {false};
// Not pad button bits: KYTY_AUTO_INPUT's right-stick holds.
constexpr uint32_t AutoInputStickLeft  = 0x80000000u;
constexpr uint32_t AutoInputStickRight = 0x40000000u;
// The left stick (movement): lup, ldown, lleft, lright, held like the right stick.
constexpr uint32_t AutoInputMoveUp    = 0x20000000u;
constexpr uint32_t AutoInputMoveDown  = 0x10000000u;
constexpr uint32_t AutoInputMoveLeft  = 0x08000000u;
constexpr uint32_t AutoInputMoveRight = 0x04000000u;

void StartAutoInput() {
	static bool started = false;
	if (started) {
		return;
	}
	started            = true;
	const char* script = std::getenv("KYTY_AUTO_INPUT");
	if (script == nullptr || script[0] == '\0') {
		return;
	}
	struct Press {
		double   at;
		uint32_t button; // pad button bits, or one of the stick holds
		int      count;
		int      hold_ms;
	};
	std::vector<Press> presses;
	std::string        text(script);
	size_t             at = 0;
	while (at < text.size()) {
		const auto end   = text.find(',', at);
		const auto item  = text.substr(at, end == std::string::npos ? std::string::npos : end - at);
		const auto colon = item.find(':');
		if (colon != std::string::npos) {
			std::string name    = item.substr(colon + 1);
			int         count   = 1;
			int         hold_ms = 150;
			if (const auto tilde = name.find('~'); tilde != std::string::npos) {
				hold_ms = std::max(1, std::atoi(name.c_str() + tilde + 1));
				name    = name.substr(0, tilde);
			}
			if (const auto star = name.find('*'); star != std::string::npos) {
				count = std::max(1, std::atoi(name.c_str() + star + 1));
				name  = name.substr(0, star);
			}
			const auto bit_of = [](const std::string& one) -> uint32_t {
				if (one == "cross") return Controller::PAD_BUTTON_CROSS;
				if (one == "circle") return Controller::PAD_BUTTON_CIRCLE;
				if (one == "square") return Controller::PAD_BUTTON_SQUARE;
				if (one == "triangle") return Controller::PAD_BUTTON_TRIANGLE;
				if (one == "up") return Controller::PAD_BUTTON_UP;
				if (one == "down") return Controller::PAD_BUTTON_DOWN;
				if (one == "left") return Controller::PAD_BUTTON_LEFT;
				if (one == "right") return Controller::PAD_BUTTON_RIGHT;
				if (one == "options") return Controller::PAD_BUTTON_OPTIONS;
				if (one == "l1") return Controller::PAD_BUTTON_L1;
				if (one == "r1") return Controller::PAD_BUTTON_R1;
				if (one == "l2") return Controller::PAD_BUTTON_L2;
				if (one == "r2") return Controller::PAD_BUTTON_R2;
				if (one == "l3") return Controller::PAD_BUTTON_L3;
				if (one == "r3") return Controller::PAD_BUTTON_R3;
				if (one == "touchpad") return Controller::PAD_BUTTON_TOUCH_PAD;
				return 0;
			};
			uint32_t button = 0;
			if (name == "rleft") {
				button = AutoInputStickLeft;
			} else if (name == "rright") {
				button = AutoInputStickRight;
			} else if (name == "lup") {
				button = AutoInputMoveUp;
			} else if (name == "ldown") {
				button = AutoInputMoveDown;
			} else if (name == "lleft") {
				button = AutoInputMoveLeft;
			} else if (name == "lright") {
				button = AutoInputMoveRight;
			} else {
				for (size_t begin = 0; begin <= name.size();) {
					const auto plus = name.find('+', begin);
					const auto bit  = bit_of(name.substr(
					    begin, plus == std::string::npos ? std::string::npos : plus - begin));
					if (bit == 0) {
						button = 0;
						break;
					}
					button |= bit;
					if (plus == std::string::npos) break;
					begin = plus + 1;
				}
			}
			if (button != 0) {
				presses.push_back(
				    {std::atof(item.substr(0, colon).c_str()), button, count, hold_ms});
			} else {
				std::fprintf(stderr, "[auto-input] cannot read \"%s\"; skipped\n", item.c_str());
			}
		}
		if (end == std::string::npos) break;
		at = end + 1;
	}
	std::thread([presses = std::move(presses)] {
		while (!g_guest_flipped.load(std::memory_order_acquire)) {
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
		}
		std::fprintf(stderr, "[auto-input] the game's first frame: the script starts\n");
		const auto start = std::chrono::steady_clock::now();
		for (const auto& press: presses) {
			std::this_thread::sleep_until(start + std::chrono::milliseconds(
			                                          static_cast<int64_t>(press.at * 1000.0)));
			if (press.button == AutoInputMoveUp || press.button == AutoInputMoveDown ||
			    press.button == AutoInputMoveLeft || press.button == AutoInputMoveRight) {
				const bool vertical =
				    press.button == AutoInputMoveUp || press.button == AutoInputMoveDown;
				const int value =
				    press.button == AutoInputMoveUp || press.button == AutoInputMoveLeft ? 0 : 255;
				const auto axis = vertical ? Controller::Axis::LeftY : Controller::Axis::LeftX;
				std::fprintf(stderr, "[auto-input] %.1f s: left stick %s for %d s\n", press.at,
				             press.button == AutoInputMoveUp     ? "up"
				             : press.button == AutoInputMoveDown ? "down"
				             : press.button == AutoInputMoveLeft ? "left"
				                                                 : "right",
				             press.count);
				Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, axis, value);
				std::this_thread::sleep_for(std::chrono::milliseconds(1000 * press.count));
				Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, axis, 128);
				continue;
			}
			if (press.button == AutoInputStickLeft || press.button == AutoInputStickRight) {
				std::fprintf(stderr, "[auto-input] %.1f s: right stick %s for %d s\n", press.at,
				             press.button == AutoInputStickLeft ? "left" : "right", press.count);
				Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID,
				                          press.button == AutoInputStickLeft ? 32 : 224, 128);
				std::this_thread::sleep_for(std::chrono::milliseconds(1000 * press.count));
				Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID, 128, 128);
				continue;
			}
			for (int i = 0; i < press.count; i++) {
				std::fprintf(stderr, "[auto-input] %.1f s: buttons 0x%x for %d ms\n", press.at,
				             press.button, press.hold_ms);
				for (uint32_t bits = press.button; bits != 0; bits &= bits - 1) {
					SetButton(bits & (~bits + 1u), true);
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(press.hold_ms));
				for (uint32_t bits = press.button; bits != 0; bits &= bits - 1) {
					SetButton(bits & (~bits + 1u), false);
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(450));
			}
		}
	}).detach();
}

void MouseToJoystick(float delta_x, float delta_y) {
	const double distance = std::hypot(delta_x, delta_y);
	const double scale =
	    std::clamp(distance * GetInputMap().MouseSensitivity() + 16.0, 64.0, 128.0) / distance;
	const auto map_axis = [scale](float delta) {
		return std::clamp(128 + static_cast<int>(std::lround(delta * scale)), 0, 255);
	};
	Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID, map_axis(delta_x),
	                          map_axis(delta_y));
}

void CenterMouseStick() {
	if (!g_mouse.output) {
		return;
	}
	Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID, 128, 128);
	g_mouse.output = false;
}

bool SetRelativeMouseMode(bool enabled) {
	if (SDL_SetWindowRelativeMouseMode(g_mouse_window, enabled)) {
		return true;
	}
	LOGF("Mouse-to-joystick relative mode failed: %s\n", SDL_GetError());
	return false;
}

int PollMouse(uint64_t now_ms) {
	if (now_ms < g_mouse.next_poll) {
		return static_cast<int>(g_mouse.next_poll - now_ms);
	}
	g_mouse.next_poll = now_ms + MOUSE_POLL_INTERVAL_MS;

	float delta_x = 0;
	float delta_y = 0;
	SDL_GetRelativeMouseState(&delta_x, &delta_y);
	if (delta_x == 0 && delta_y == 0) {
		CenterMouseStick();
	} else {
		MouseToJoystick(delta_x, delta_y);
		g_mouse.output = true;
	}
	return MOUSE_POLL_INTERVAL_MS;
}

bool IsCursorActivity(const SDL_Event& event) {
	SDL_MouseID which;
	switch (event.type) {
		case SDL_EVENT_MOUSE_MOTION:
			if (event.motion.xrel == 0.0f && event.motion.yrel == 0.0f) {
				return false;
			}
			which = event.motion.which;
			break;
		case SDL_EVENT_MOUSE_BUTTON_DOWN:
		case SDL_EVENT_MOUSE_BUTTON_UP: which = event.button.which; break;
		case SDL_EVENT_MOUSE_WHEEL: which = event.wheel.which; break;
		default: return false;
	}
	return which != SDL_TOUCH_MOUSEID && which != SDL_PEN_MOUSEID;
}

} // namespace

void HostInputInit(SDL_Window* window) {
	GetInputMap();
	g_mouse_window = window;
	StartAutoInput();
	if (Config::HideCursorEnabled()) {
		g_cursor_hide_at = SDL_GetTicks() + CURSOR_IDLE_HIDE_MS;
	}
#ifdef _WIN32
	// Opt-in local automation follows the normal key mapping without stealing focus.
	const char* diagnostic_input = std::getenv("KYTY_DIAGNOSTIC_INPUT");
	if (diagnostic_input != nullptr && std::string_view(diagnostic_input) == "1") {
		g_diagnostic_key_message = RegisterWindowMessageW(L"Kyty.Diagnostic.Key");
		if (g_diagnostic_key_message != 0) {
			SDL_SetWindowsMessageHook(DiagnosticInputMessage, window);
		}
	}
#endif
}

void HostInputShutdown() {
#ifdef _WIN32
	if (g_diagnostic_key_message != 0) {
		SDL_SetWindowsMessageHook(nullptr, nullptr);
		g_diagnostic_key_message = 0;
	}
#endif
	if (g_mouse.enabled) {
		SetRelativeMouseMode(false);
		CenterMouseStick();
		g_mouse = {};
	}
	g_mouse_window   = nullptr;
	g_cursor_hide_at = 0;
	if (Config::HideCursorEnabled()) {
		SDL_ShowCursor();
	}
}

void HostInputKey(int key_code, bool down) {
	const auto& map = GetInputMap();
	if (map.Custom()) {
		SetControl(map.FindKey(key_code), down);
	} else {
		DefaultKeyboardInput(key_code, down);
	}
}

void HostInputMouseButton(uint8_t mouse_button, bool down) {
	const auto& map = GetInputMap();
	if (map.Custom() && mouse_button != 0) {
		SetControl(map.FindMouseButton(mouse_button), down);
	}
}

void HostInputToggleMouseToJoystick() {
	if (g_mouse.enabled) {
		SetRelativeMouseMode(false);
		CenterMouseStick();
		g_mouse = {};
		LOGF("Mouse to right stick: disabled\n");
		return;
	}

	if (!SetRelativeMouseMode(true)) {
		return;
	}
	g_mouse.enabled = true;
	LOGF("Mouse to right stick: enabled (F7 to release)\n");
}

bool HostInputWaitEvent(SDL_Event* event) {
	int timeout = -1;
	if (!g_mouse.enabled || SDL_GetKeyboardFocus() != g_mouse_window) {
		g_mouse.next_poll = 0;
		CenterMouseStick();
	} else {
		if (g_mouse.next_poll == 0) {
			SDL_GetRelativeMouseState(nullptr, nullptr);
			g_mouse.next_poll = SDL_GetTicks() + MOUSE_POLL_INTERVAL_MS;
		}
		timeout = PollMouse(SDL_GetTicks());
	}

	if (g_cursor_hide_at != 0) {
		const auto now_ms = SDL_GetTicks();
		const int  cursor_timeout =
		    now_ms < g_cursor_hide_at ? static_cast<int>(g_cursor_hide_at - now_ms) : 0;
		timeout = timeout < 0 ? cursor_timeout : std::min(timeout, cursor_timeout);
	}
	const bool has_event = SDL_WaitEventTimeout(event, timeout);

	if (Config::HideCursorEnabled()) {
		const auto now_ms = SDL_GetTicks();
		if (has_event && !g_mouse.enabled && IsCursorActivity(*event) &&
		    SDL_GetWindowFromEvent(event) == g_mouse_window) {
			SDL_ShowCursor();
			g_cursor_hide_at = now_ms + CURSOR_IDLE_HIDE_MS;
		} else if (g_cursor_hide_at != 0 && now_ms >= g_cursor_hide_at) {
			SDL_HideCursor();
			g_cursor_hide_at = 0;
		}
	}

	if (has_event && event->type == SDL_EVENT_WINDOW_FOCUS_LOST &&
	    event->window.windowID == SDL_GetWindowID(g_mouse_window)) {
		g_mouse.next_poll = 0;
		CenterMouseStick();
	}
	return has_event;
}

void HostInputOnGuestFlip() {
	if (!g_guest_flipped.load(std::memory_order_relaxed)) {
		g_guest_flipped.store(true, std::memory_order_release);
	}
}

} // namespace Libs::Graphics
