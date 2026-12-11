#ifndef KYTY_COMMON_PROFILERIMAGES_H_
#define KYTY_COMMON_PROFILERIMAGES_H_

#include <cstdint>

// Kept out of profiler.h: the shader recompiler includes that header, and the shader disk cache's
// version hashes every header the recompiler includes (a change here would invalidate the cache).
namespace Profiler {

// MarkFrame calls so far.
uint64_t FramesMarked();
// A screenshot for Tracy's frame view (shown when hovering over a frame): RGBA8, width and height
// multiples of 4, taken `frames_ago` marked frames ago. Dropped unless a viewer is connected.
void SendFrameImage(const void* rgba, uint16_t width, uint16_t height, uint8_t frames_ago);

} // namespace Profiler

#endif // KYTY_COMMON_PROFILERIMAGES_H_
