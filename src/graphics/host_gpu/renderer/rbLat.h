#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RBLAT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RBLAT_H_

// v466, KYTY_RB_LAT=1 (diagnostic): the two GPU round trips X1 found.
// Site A, a guest thread's readback wait (BufferCache::ReadMemory, the semaphore wait): at the
// wait's start the tick waited for, CurrentTick, the GPU's known tick, VkSubmittedTick, and the
// writer tick of the range (BufferCache::LatestGpuWriteTick: the latest GPU write noted in the
// range's 1 MiB blocks or a large write over it). Class: "data ready" when that writer tick is
// done at the wait's start, else "not produced"; no write noted: "no writer".
// Site B, the GPU thread's idle wait for an SRT download (graphicsRun.cpp, WaitSrtDownload):
// the same ticks; the writer tick is the latest of the downloads waited for (StartSrtReadback);
// and per deferred SRT read, the words the walk read before the download compared with the words
// it reads after (the dispatch's next refresh), by shader hash.
// Also the async download copies recorded (DownloadBufferMemory<true>) and how many were for a
// page with a site-A wait in the last 60 frames. Per 5 s as [rb-lat].
// v467: a byte-precise record of GPU writes (BufferCache::NoteGpuWriteTick: begin, end, tick and
// the shader whose bindings were prepared, BufferCache::s_diag_shader_hash), the 32 newest per
// 1 MiB block plus the 64 newest writes over more than 64 blocks. Each site-A wait and each
// deferred SRT read is classed against it: "inside" (a recorded write covers bytes read),
// "same page" (only the 4 KB page is shared with a recorded write), "no record"; with the newest
// covering writer's shader. Site A also gets its wall time: the union of all guest threads'
// blocked intervals (semaphore waits, and semaphore + copy-path waits), next to the summed time.

#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "common/cachedGetenv.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::RbLat {

inline bool Enabled() {
	static const bool enabled = [] {
		const char* value = KYTY_ENV("KYTY_RB_LAT");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

enum Class : int { Ready = 0, NotProduced = 1, NoWriter = 2, ClassCount = 3 };

namespace Detail {

constexpr size_t MaxSamples = 8192;

struct Samples {
	std::vector<uint64_t> backlog, blocked_us;
	void Add(uint64_t b, uint64_t us) {
		if (backlog.size() < MaxSamples) {
			backlog.push_back(b);
			blocked_us.push_back(us);
		}
	}
	void Clear() {
		backlog.clear();
		blocked_us.clear();
	}
};

inline uint64_t Pct(std::vector<uint64_t> v, double p) {
	if (v.empty()) return 0;
	const size_t k = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())));
	std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
	return v[k];
}

struct Site {
	uint64_t waits = 0, ns = 0, submitted = 0, writes = 0;
	uint64_t cls_n[ClassCount] {}, cls_ns[ClassCount] {};
	Samples  cls_samples[ClassCount];
	void Clear() {
		waits = ns = submitted = writes = 0;
		for (int i = 0; i < ClassCount; i++) {
			cls_n[i] = cls_ns[i] = 0;
			cls_samples[i].Clear();
		}
	}
};

struct Range {
	uint64_t size = 0, waits = 0, ns = 0, cls[ClassCount] {};
};

struct SrtPending {
	uint64_t              tick = 0, hash = 0, frame = 0;
	std::vector<uint32_t> words;
};

enum WClass : int { WInside = 0, WSamePage = 1, WNone = 2, WClassCount = 3 };

struct WriteRec {
	uint64_t begin = 0, end = 0, tick = 0, hash = 0;
};
struct WriteLog {
	std::mutex                                          mutex;
	std::unordered_map<uint64_t, std::vector<WriteRec>> blocks; // 1 MiB block -> newest writes
	std::unordered_map<uint64_t, uint32_t>              next;   // block -> ring position
	std::vector<WriteRec>                               large;
	uint32_t                                            large_next = 0;
};
inline WriteLog& Writes() {
	static WriteLog log;
	return log;
}
struct WLookup {
	int      cls  = WNone;
	uint64_t hash = 0, tick = 0;
};
inline void Consider(const WriteRec& w, uint64_t b, uint64_t e, uint64_t pb, uint64_t pe, WLookup& r) {
	if (w.end <= pb || w.begin >= pe) return;
	const bool inside = w.begin < e && w.end > b;
	if (inside) {
		if (r.cls != WInside || w.tick >= r.tick) r = {WInside, w.hash, w.tick};
	} else if (r.cls == WNone || (r.cls == WSamePage && w.tick >= r.tick)) {
		r = {WSamePage, w.hash, w.tick};
	}
}
inline WLookup LookupWrite(uint64_t b, uint64_t e) {
	if (e <= b) e = b + 1;
	const uint64_t  pb = b & ~uint64_t {4095}, pe = (e + 4095) & ~uint64_t {4095};
	WLookup         r;
	auto&           log = Writes();
	std::lock_guard lock(log.mutex);
	for (uint64_t block = pb >> 20u; block <= (pe - 1) >> 20u; block++) {
		if (const auto it = log.blocks.find(block); it != log.blocks.end()) {
			for (const auto& w: it->second) Consider(w, b, e, pb, pe, r);
		}
	}
	for (const auto& w: log.large) Consider(w, b, e, pb, pe, r);
	return r;
}

struct WStat {
	uint64_t n[WClassCount] {}, ns[WClassCount] {};
};

struct State {
	std::mutex                                     mutex;
	std::chrono::steady_clock::time_point          last   = std::chrono::steady_clock::now();
	uint64_t                                       frames = 0;
	Site                                           a, b;
	std::map<uint64_t, Range>                      ranges;  // site A, by page
	std::map<std::string, uint64_t>                threads; // site A, ns by guest thread
	std::unordered_map<uint64_t, uint64_t>         waited_pages; // page -> frame of the last site-A wait
	std::unordered_map<uint64_t, uint64_t>         srt_writer;   // download tick -> latest writer tick
	std::unordered_map<uint64_t, SrtPending>       srt_pending;  // address ^ size << 48 -> before-download words
	std::map<uint64_t, std::pair<uint64_t, uint64_t>> srt_shaders; // hash -> (words compared, changed)
	uint64_t srt_compared = 0, srt_changed = 0, srt_reads_compared = 0, srt_reads_changed = 0;
	uint64_t downloads = 0, downloads_waited = 0, copy_path_waits = 0, copy_path_ns = 0;
	// v467
	WStat                                      a_w;          // site A by write class
	std::unordered_map<uint64_t, uint64_t>     a_writer_ns;  // site A: writer shader -> blocked ns
	std::unordered_map<uint64_t, uint64_t>     a_writer_n;
	std::vector<std::pair<uint64_t, uint64_t>> a_sem_iv, a_all_iv; // blocked intervals (steady ns)
	std::map<uint64_t, WStat>                  b_readers;    // reader shader -> deferred reads by class
	std::unordered_map<uint64_t, uint64_t>     b_writer_n;   // inside-class writer shader -> reads
	WStat                                      b_w;
	// v468 (T3): per reader shader, deferred reads by what the word feeds (bit mask) and by site
	struct FeedSite {
		uint64_t n = 0, last_address = 0;
		uint32_t feeds = 0, cond = 0;
	};
	std::map<uint64_t, std::map<uint32_t, uint64_t>>  b_feeds;      // reader -> feeds mask -> reads
	std::map<uint64_t, std::map<uint64_t, FeedSite>>  b_feed_sites; // reader -> site -> stats
};
inline State& Get() {
	static State state;
	return state;
}
inline uint64_t Frame() {
	return GpuTiming::Detail::g_frames.load(std::memory_order_relaxed);
}

inline void PrintSite(const char* name, Site& s, double f) {
	static const char* names[ClassCount] = {"data ready", "not produced", "no writer noted"};
	std::fprintf(stderr,
	             "[rb-lat] %s: waits %.2f/f, blocked %.3f ms/f, waited tick already submitted %.0f %%, writer "
	             "noted %.0f %%\n",
	             name, static_cast<double>(s.waits) / f, static_cast<double>(s.ns) / 1e6 / f,
	             s.waits != 0 ? 100.0 * static_cast<double>(s.submitted) / static_cast<double>(s.waits) : 0.0,
	             s.waits != 0 ? 100.0 * static_cast<double>(s.writes) / static_cast<double>(s.waits) : 0.0);
	for (int c = 0; c < ClassCount; c++) {
		auto& x = s.cls_samples[c];
		std::fprintf(stderr,
		             "[rb-lat]   %s %-15s %5.1f %% of waits, %6.3f ms/f | backlog ticks p50 %llu p90 %llu | blocked "
		             "us p50 %llu p90 %llu\n",
		             name, names[c],
		             s.waits != 0 ? 100.0 * static_cast<double>(s.cls_n[c]) / static_cast<double>(s.waits) : 0.0,
		             static_cast<double>(s.cls_ns[c]) / 1e6 / f, (unsigned long long)Pct(x.backlog, 0.5),
		             (unsigned long long)Pct(x.backlog, 0.9), (unsigned long long)Pct(x.blocked_us, 0.5),
		             (unsigned long long)Pct(x.blocked_us, 0.9));
	}
}

inline void PrintIfDue(State& s) {
	const auto now = std::chrono::steady_clock::now();
	if (now - s.last < std::chrono::seconds(5)) return;
	s.last            = now;
	const uint64_t fn = Frame();
	const double   f  = fn > s.frames ? static_cast<double>(fn - s.frames) : 1.0;
	s.frames          = fn;
	std::fprintf(stderr, "[rb-lat] 5 s: %.0f frames\n", f);
	PrintSite("A guest readback", s.a, f);
	std::fprintf(stderr, "[rb-lat]   A copy-readback path (not a semaphore wait): waits %.2f/f, %.3f ms/f\n",
	             static_cast<double>(s.copy_path_waits) / f, static_cast<double>(s.copy_path_ns) / 1e6 / f);
	std::vector<std::pair<uint64_t, Range>> top(s.ranges.begin(), s.ranges.end());
	std::sort(top.begin(), top.end(), [](const auto& x, const auto& y) { return x.second.ns > y.second.ns; });
	for (size_t i = 0; i < top.size() && i < 10; i++) {
		const auto& r = top[i].second;
		std::fprintf(stderr,
		             "[rb-lat]   A range 0x%012llx +%llu: %.3f ms/f, waits %.2f/f, ready %llu not-produced %llu "
		             "no-writer %llu\n",
		             (unsigned long long)(top[i].first << 12u), (unsigned long long)r.size,
		             static_cast<double>(r.ns) / 1e6 / f, static_cast<double>(r.waits) / f,
		             (unsigned long long)r.cls[Ready], (unsigned long long)r.cls[NotProduced],
		             (unsigned long long)r.cls[NoWriter]);
	}
	std::string threads;
	for (const auto& [name, ns]: s.threads) {
		char item[96];
		std::snprintf(item, sizeof(item), " %s %.2f ms/f;", name.c_str(), static_cast<double>(ns) / 1e6 / f);
		threads += item;
	}
	std::fprintf(stderr, "[rb-lat]   A by guest thread:%s\n", threads.c_str());
	PrintSite("B SRT download", s.b, f);
	std::fprintf(stderr,
	             "[rb-lat]   B SRT reads compared before/after their download: %llu reads, %llu changed (%.1f %%); "
	             "%llu words, %llu changed (%.1f %%)\n",
	             (unsigned long long)s.srt_reads_compared, (unsigned long long)s.srt_reads_changed,
	             s.srt_reads_compared != 0
	                 ? 100.0 * static_cast<double>(s.srt_reads_changed) / static_cast<double>(s.srt_reads_compared)
	                 : 0.0,
	             (unsigned long long)s.srt_compared, (unsigned long long)s.srt_changed,
	             s.srt_compared != 0 ? 100.0 * static_cast<double>(s.srt_changed) / static_cast<double>(s.srt_compared)
	                                 : 0.0);
	std::vector<std::pair<uint64_t, std::pair<uint64_t, uint64_t>>> shaders(s.srt_shaders.begin(), s.srt_shaders.end());
	std::sort(shaders.begin(), shaders.end(),
	          [](const auto& x, const auto& y) { return x.second.first > y.second.first; });
	for (size_t i = 0; i < shaders.size() && i < 10; i++) {
		std::fprintf(stderr, "[rb-lat]   B shader %016llx: %llu words compared, %llu changed\n",
		             (unsigned long long)shaders[i].first, (unsigned long long)shaders[i].second.first,
		             (unsigned long long)shaders[i].second.second);
	}
	std::fprintf(stderr,
	             "[rb-lat]   downloads recorded (async path) %.2f/f, of them for a page with a guest wait in the "
	             "last 60 frames %.2f/f\n",
	             static_cast<double>(s.downloads) / f, static_cast<double>(s.downloads_waited) / f);
	{
		static const char* wn[WClassCount] = {"inside a recorded write", "same 4 KB page only", "no record"};
		uint64_t           at = 0, bt = 0;
		for (int c = 0; c < WClassCount; c++) {
			at += s.a_w.n[c];
			bt += s.b_w.n[c];
		}
		for (int c = 0; c < WClassCount; c++) {
			std::fprintf(stderr, "[rb-lat]   A write class %-24s %5.1f %% of waits, %6.3f ms/f\n", wn[c],
			             at != 0 ? 100.0 * static_cast<double>(s.a_w.n[c]) / static_cast<double>(at) : 0.0,
			             static_cast<double>(s.a_w.ns[c]) / 1e6 / f);
		}
		std::vector<std::pair<uint64_t, uint64_t>> aw(s.a_writer_ns.begin(), s.a_writer_ns.end());
		std::sort(aw.begin(), aw.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
		for (size_t i = 0; i < aw.size() && i < 10; i++) {
			std::fprintf(stderr, "[rb-lat]   A writer shader %016llx: %.3f ms/f blocked, %.2f waits/f\n",
			             (unsigned long long)aw[i].first, static_cast<double>(aw[i].second) / 1e6 / f,
			             static_cast<double>(s.a_writer_n[aw[i].first]) / f);
		}
		auto union_ns = [](std::vector<std::pair<uint64_t, uint64_t>>& v) {
			std::sort(v.begin(), v.end());
			uint64_t total = 0, cb = 0, ce = 0;
			bool     open  = false;
			for (const auto& [b, e]: v) {
				if (!open || b > ce) {
					if (open) total += ce - cb;
					cb   = b;
					ce   = e;
					open = true;
				} else {
					ce = std::max(ce, e);
				}
			}
			if (open) total += ce - cb;
			return total;
		};
		std::fprintf(stderr,
		             "[rb-lat]   A wall (union of guest threads' blocked time): semaphore waits %.3f ms/f, semaphore "
		             "+ copy-path %.3f ms/f (summed: %.3f, %.3f)\n",
		             static_cast<double>(union_ns(s.a_sem_iv)) / 1e6 / f,
		             static_cast<double>(union_ns(s.a_all_iv)) / 1e6 / f, static_cast<double>(s.a.ns) / 1e6 / f,
		             static_cast<double>(s.a.ns + s.copy_path_ns) / 1e6 / f);
		for (int c = 0; c < WClassCount; c++) {
			std::fprintf(stderr, "[rb-lat]   B write class %-24s %5.1f %% of deferred reads (%.2f/f)\n", wn[c],
			             bt != 0 ? 100.0 * static_cast<double>(s.b_w.n[c]) / static_cast<double>(bt) : 0.0,
			             static_cast<double>(s.b_w.n[c]) / f);
		}
		for (const auto& [hash, w]: s.b_readers) {
			std::fprintf(stderr, "[rb-lat]   B reader shader %016llx: inside %llu, same page %llu, no record %llu\n",
			             (unsigned long long)hash, (unsigned long long)w.n[WInside],
			             (unsigned long long)w.n[WSamePage], (unsigned long long)w.n[WNone]);
		}
		std::vector<std::pair<uint64_t, uint64_t>> bw(s.b_writer_n.begin(), s.b_writer_n.end());
		std::sort(bw.begin(), bw.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
		for (size_t i = 0; i < bw.size() && i < 10; i++) {
			std::fprintf(stderr, "[rb-lat]   B inside-class writer shader %016llx: %llu reads\n",
			             (unsigned long long)bw[i].first, (unsigned long long)bw[i].second);
		}
		auto feed_names = [](uint32_t m) {
			static const char* n[6] = {"image/sampler", "buffer-desc", "read-address", "condition", "stored", "other"};
			std::string out;
			for (int i = 0; i < 6; i++) {
				if ((m & (1u << i)) != 0) out += std::string(out.empty() ? "" : "+") + n[i];
			}
			return out.empty() ? std::string("no-uses") : out;
		};
		for (const auto& [reader, masks]: s.b_feeds) {
			std::string text;
			for (const auto& [mask, n]: masks) {
				text += " " + feed_names(mask) + " " + std::to_string(n) + ";";
			}
			std::fprintf(stderr, "[rb-lat]   B feeds %016llx:%s\n", (unsigned long long)reader, text.c_str());
			std::vector<std::pair<uint64_t, State::FeedSite>> sites(s.b_feed_sites[reader].begin(),
			                                                        s.b_feed_sites[reader].end());
			std::sort(sites.begin(), sites.end(), [](const auto& x, const auto& y) { return x.second.n > y.second.n; });
			for (size_t i = 0; i < sites.size() && i < 4; i++) {
				const auto id = sites[i].first;
				std::fprintf(stderr,
				             "[rb-lat]     site op %llu%s pc 0x%llx: %llu reads, feeds %s, in condition %u, last 0x%llx\n",
				             (unsigned long long)(id >> 48u), ((id >> 40u) & 1u) != 0 ? " (flat slot)" : "",
				             (unsigned long long)(id & 0xffffffffull), (unsigned long long)sites[i].second.n,
				             feed_names(sites[i].second.feeds).c_str(), sites[i].second.cond,
				             (unsigned long long)sites[i].second.last_address);
			}
		}
		s.b_feeds.clear();
		s.b_feed_sites.clear();
		s.a_w = {};
		s.b_w = {};
		s.a_writer_ns.clear();
		s.a_writer_n.clear();
		s.a_sem_iv.clear();
		s.a_all_iv.clear();
		s.b_readers.clear();
		s.b_writer_n.clear();
	}
	s.a.Clear();
	s.b.Clear();
	s.ranges.clear();
	s.threads.clear();
	s.srt_shaders.clear();
	s.srt_compared = s.srt_changed = s.srt_reads_compared = s.srt_reads_changed = 0;
	s.downloads = s.downloads_waited = s.copy_path_waits = s.copy_path_ns = 0;
	if (s.waited_pages.size() > 65536u) {
		std::erase_if(s.waited_pages, [fn](const auto& p) { return p.second + 60u < fn; });
	}
	if (s.srt_writer.size() > 65536u) s.srt_writer.clear();
	if (s.srt_pending.size() > 65536u) {
		std::erase_if(s.srt_pending, [fn](const auto& p) { return p.second.frame + 60u < fn; });
	}
}

inline int Classify(uint64_t writer, uint64_t known) {
	return writer == 0 ? NoWriter : writer <= known ? Ready : NotProduced;
}

inline void AddWait(Site& site, uint64_t waited, uint64_t known, uint64_t submitted_tick, uint64_t writer,
                    uint64_t ns, int cls) {
	site.waits++;
	site.ns += ns;
	site.submitted += waited <= submitted_tick ? 1u : 0u;
	site.writes += writer != 0 ? 1u : 0u;
	site.cls_n[cls]++;
	site.cls_ns[cls] += ns;
	site.cls_samples[cls].Add(waited > known ? waited - known : 0, ns / 1000u);
}

} // namespace Detail

// Site A: a guest thread's semaphore wait in ReadMemory.
inline uint64_t SteadyNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}
inline void NoteGuestWait(uint64_t vaddr, uint64_t size, uint64_t waited, uint64_t known, uint64_t submitted,
                          uint64_t writer, uint64_t ns, const char* thread, int wcls = Detail::WNone,
                          uint64_t whash = 0) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	{
		const uint64_t end = SteadyNs();
		s.a_w.n[wcls]++;
		s.a_w.ns[wcls] += ns;
		s.a_writer_ns[whash] += ns;
		s.a_writer_n[whash]++;
		if (s.a_sem_iv.size() < 400000u) s.a_sem_iv.emplace_back(end - ns, end);
		if (s.a_all_iv.size() < 400000u) s.a_all_iv.emplace_back(end - ns, end);
	}
	const int       cls = Detail::Classify(writer, known);
	Detail::AddWait(s.a, waited, known, submitted, writer, ns, cls);
	auto& r = s.ranges[vaddr >> 12u];
	r.size  = std::max(r.size, size);
	r.waits++;
	r.ns += ns;
	r.cls[cls]++;
	if (s.ranges.size() > 4096u) s.ranges.erase(std::prev(s.ranges.end()));
	s.threads[thread != nullptr && thread[0] != '\0' ? thread : "?"] += ns;
	s.waited_pages[vaddr >> 12u] = Detail::Frame();
	Detail::PrintIfDue(s);
}
inline void NoteGuestCopyWait(uint64_t ns) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	s.copy_path_waits++;
	s.copy_path_ns += ns;
	const uint64_t end = SteadyNs();
	if (s.a_all_iv.size() < 400000u) s.a_all_iv.emplace_back(end - ns, end);
}
// StartSrtReadback (GPU thread): a download for SRT bytes recorded at `tick`, their writer tick.
inline void NoteSrtDownload(uint64_t tick, uint64_t writer) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	auto&           w = s.srt_writer[tick];
	w                 = std::max(w, writer == 0 ? uint64_t {1} << 63u : writer); // top bit: none noted
}
// Site B: the GPU thread's idle wait for an SRT download tick.
inline void NoteSrtWait(uint64_t waited, uint64_t known, uint64_t submitted, uint64_t ns) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	uint64_t        writer = 0;
	if (const auto it = s.srt_writer.find(waited); it != s.srt_writer.end()) {
		writer = (it->second >> 63u) != 0 ? 0 : it->second;
	}
	Detail::AddWait(s.b, waited, known, submitted, writer, ns, Detail::Classify(writer, known));
	Detail::PrintIfDue(s);
}
// SrtDeferRead: the words a deferred SRT read saw before its download (written: true), or the
// words the same read sees after it (written: false), which are compared with the first.
inline void NoteSrtRead(uint64_t address, std::span<const uint32_t> words, bool before, uint64_t tick, uint64_t hash) {
	auto&           s   = Detail::Get();
	std::lock_guard lock(s.mutex);
	const uint64_t  key = address ^ (static_cast<uint64_t>(words.size()) << 48u);
	if (before) {
		auto& p = s.srt_pending[key];
		p.tick  = tick;
		p.hash  = hash;
		p.frame = Detail::Frame();
		p.words.assign(words.begin(), words.end());
		return;
	}
	const auto it = s.srt_pending.find(key);
	if (it == s.srt_pending.end()) return;
	uint64_t changed = 0;
	for (size_t i = 0; i < words.size() && i < it->second.words.size(); i++) {
		changed += words[i] != it->second.words[i] ? 1u : 0u;
	}
	s.srt_compared += words.size();
	s.srt_changed += changed;
	s.srt_reads_compared++;
	s.srt_reads_changed += changed != 0 ? 1u : 0u;
	auto& sh = s.srt_shaders[it->second.hash];
	sh.first += words.size();
	sh.second += changed;
	s.srt_pending.erase(it);
}
// v467: BufferCache::NoteGpuWriteTick, a GPU write of [begin, end) recorded at `tick` by `hash`.
inline void NoteWrite(uint64_t begin, uint64_t end, uint64_t tick, uint64_t hash) {
	if (end <= begin) return;
	auto&                  log = Detail::Writes();
	std::lock_guard        lock(log.mutex);
	const Detail::WriteRec w {begin, end, tick, hash};
	const uint64_t         first = begin >> 20u, last = (end - 1) >> 20u;
	if (last - first >= 64u) {
		if (log.large.size() < 64u) {
			log.large.push_back(w);
		} else {
			log.large[log.large_next++ % 64u] = w;
		}
		return;
	}
	for (uint64_t block = first; block <= last; block++) {
		auto& v = log.blocks[block];
		if (v.size() < 32u) {
			v.push_back(w);
		} else {
			v[log.next[block]++ % 32u] = w;
		}
	}
}
// v467: class of a guest read of [begin, end) against the write record (site A, GPU thread).
inline Detail::WLookup ClassifyRead(uint64_t begin, uint64_t end) {
	return Detail::LookupWrite(begin, end);
}
// v467: a deferred SRT read of [begin, end) by shader `reader`.
inline void NoteSrtDeferClass(uint64_t begin, uint64_t end, uint64_t reader) {
	const auto      w = Detail::LookupWrite(begin, end);
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	s.b_w.n[w.cls]++;
	s.b_readers[reader].n[w.cls]++;
	if (w.cls == Detail::WInside) s.b_writer_n[w.hash]++;
}
// v468 (T3): a deferred SRT read by `reader`: what the word feeds (SrtCurrentReadFeeds bits), its
// read site (opcode, flat-slot bit, guest pc), and whether a condition was being evaluated.
inline void NoteSrtFeeds(uint64_t reader, uint32_t feeds, uint64_t site, uint64_t address, bool condition) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	s.b_feeds[reader][feeds]++;
	auto& fs        = s.b_feed_sites[reader][site];
	fs.n++;
	fs.feeds |= feeds;
	fs.cond += condition ? 1u : 0u;
	fs.last_address = address;
}
// DownloadBufferMemory<true> recorded a download of [begin, end).
inline void NoteDownload(uint64_t begin, uint64_t end) {
	auto&           s = Detail::Get();
	std::lock_guard lock(s.mutex);
	s.downloads++;
	const uint64_t fn = Detail::Frame();
	for (uint64_t page = begin >> 12u; page <= ((end > 0 ? end - 1 : 0) >> 12u) && page - (begin >> 12u) < 4096u; page++) {
		if (const auto it = s.waited_pages.find(page); it != s.waited_pages.end() && it->second + 60u >= fn) {
			s.downloads_waited++;
			break;
		}
	}
}

} // namespace Libs::Graphics::RbLat

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RBLAT_H_
