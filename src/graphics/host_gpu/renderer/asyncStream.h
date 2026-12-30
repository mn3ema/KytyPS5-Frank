#ifndef KYTY_GRAPHICS_ASYNC_STREAM_H_
#define KYTY_GRAPHICS_ASYNC_STREAM_H_

// w12 (12-12, docs/multithread_cp_plan_20261212.md M1): KYTY_ASYNC_STREAM=1 (with KYTY_ASYNC_THREAD=1).
// Measured 12-12 (r1_async vs q2/q4): the async-compute thread as built costs +7.8 ms of GPU time a frame at
// equal work, the same command buffers: its compute is recorded straight into the shared stream, packet by
// packet, so every compute packet ends the graphics thread's render pass (render-pass begins +33 %, m1/m2).
// With the stream mode the async thread records everything into its own segment; the segment joins the main
// stream when no render pass is open (at once if none is, else at the graphics thread's next EndRendering, at the
// latest before the command buffer is submitted, so in the same tick its marks were made), and before a
// main-queue readback download. The async thread never ends or tests the graphics thread's render pass.

#include "common/cachedGetenv.h"

namespace Libs::Graphics::AsyncStream {

inline bool On() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_ASYNC_STREAM");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

inline thread_local bool t_thread = false; // this is the async thread in stream mode
inline thread_local bool t_bypass = false; // the scheduler ends the main pass on its behalf
inline thread_local bool t_rendering = false; // w12b: the async thread's own pass is open in its segment

inline bool OnThisThread() noexcept {
	return t_thread;
}

struct Bypass {
	bool saved = t_bypass;
	Bypass() { t_bypass = true; }
	~Bypass() { t_bypass = saved; }
	Bypass(const Bypass&)            = delete;
	Bypass& operator=(const Bypass&) = delete;
};

} // namespace Libs::Graphics::AsyncStream

#endif // KYTY_GRAPHICS_ASYNC_STREAM_H_
