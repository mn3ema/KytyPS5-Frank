#include "graphics/host_gpu/renderer/drawPrep.h"
#include "common/cachedGetenv.h"
#include "graphics/host_gpu/renderer/drawPipe.h"
#include "graphics/host_gpu/renderer/syncToggle.h"
#include "graphics/host_gpu/timeline.h"
#include "common/fpsLog.h"

#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/pm4.h"
#include "kernel/memory.h"

#include <unordered_map>
#include <vector>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <unordered_set>

namespace Libs::Graphics::DrawPrep {

namespace {

// Results waiting for the GPU thread; the scanner waits while there are more.
constexpr size_t MaxPending = 8192;

// Results the GPU thread is done with go back to the scanner with their buffers, so that neither
// thread frees what the other allocated (slow across threads on the Windows heap).
constexpr size_t MaxRecycled = 4096;

struct Store {
	std::mutex                mutex;
	std::condition_variable   space;
	std::array<std::deque<PacketResult>, MaxQueues> pending; // per queue
	std::vector<PacketResult> recycled;
};

Store& GetStore() {
	static Store store;
	return store;
}

thread_local Key  t_current {};
thread_local bool t_has_current = false;
// GPU thread progress per queue, packed: submission (40 bits), ordinal (24 bits).
std::array<std::atomic<uint64_t>, MaxQueues> g_progress {};

std::array<std::atomic<uint64_t>, static_cast<size_t>(Counter::Count)> g_counters {};

struct GoodPairs {
	std::unordered_set<uint64_t> vertex, pixel; // w282: the shaders of the pairs
	std::shared_mutex            mutex;
	std::unordered_set<uint64_t> pairs;
};

GoodPairs& GetGoodPairs() {
	static GoodPairs pairs;
	return pairs;
}

uint64_t PairKey(uint64_t vs_addr, uint64_t ps_addr) {
	// Shader addresses are 256-byte aligned guest addresses below 2^48.
	return (vs_addr >> 8u) * 0x9e3779b97f4a7c15ull ^ (ps_addr >> 8u);
}

} // namespace

bool Enabled() {
	static const bool enabled = [] {
		// On by default since 2026-10-09 (verify: 0 mismatches over the new games of 2026-10-08
		// and -09; +9 % at the Leap Attack prompt, +13 % in the fight); KYTY_DRAW_PREP=0 turns it off.
		const char* value = KYTY_ENV("KYTY_DRAW_PREP");
		return value == nullptr || value[0] != '0';
	}();
	return enabled;
}

int VerifyMode() {
	static const int mode = [] {
		const char* value = KYTY_ENV("KYTY_DRAW_PREP_VERIFY");
		if (value == nullptr || value[0] == '\0' || value[0] == '0') {
			return 0;
		}
		return std::strcmp(value, "exit") == 0 ? 2 : 1;
	}();
	return mode;
}

bool CountsAsDrawOrDispatch(uint32_t opcode) {
	switch (opcode) {
		case Pm4::IT_DRAW_INDEX_2:
		case Pm4::IT_DRAW_INDEX_OFFSET_2:
		case Pm4::IT_DRAW_INDEX_AUTO:
		case Pm4::IT_DISPATCH_DRAW_PREAMBLE:
		case Pm4::IT_DRAW_INDIRECT:
		case Pm4::IT_DRAW_INDEX_INDIRECT:
		case Pm4::IT_DRAW_INDIRECT_MULTI:
		case Pm4::IT_DRAW_INDEX_INDIRECT_MULTI:
		case Pm4::IT_DISPATCH_DRAW:
		case Pm4::IT_DISPATCH_DIRECT:
		case Pm4::IT_DISPATCH_INDIRECT: return true;
		default: return false;
	}
}

void ReadSet::Add(uint64_t address, const void* data, uint32_t size) {
	if (size == 0) {
		return;
	}
	const auto offset = static_cast<uint32_t>(m_bytes.size());
	m_bytes.resize(m_bytes.size() + size);
	std::memcpy(m_bytes.data() + offset, data, size);
	if (!m_ranges.empty()) {
		auto& last = m_ranges.back();
		if (last.address + last.size == address && last.offset + last.size == offset) {
			last.size += size;
			return;
		}
	}
	m_ranges.push_back({address, offset, size});
}

void ReadSet::NotePages(uint64_t address, uint64_t size) {
	if (size == 0) {
		return;
	}
	const uint64_t first = address >> 12u, last = (address + size - 1) >> 12u;
	for (uint64_t p = first; p <= last; p++) {
		const uint64_t page  = p << 12u;
		bool           known = false;
		// Reads come in order; a page is usually the last or one of the last few noted.
		for (size_t i = m_pages.size(); i-- > 0 && i + 8 >= m_pages.size();) {
			if (m_pages[i].page == page) {
				known = true;
				break;
			}
		}
		if (!known) {
			for (const auto& entry: m_pages) {
				if (entry.page == page) {
					known = true;
					break;
				}
			}
		}
		if (!known) {
			m_pages.push_back({page, CleanStamp::Capture(page)});
		}
	}
}

void ReadSet::PoisonPages(uint64_t address, uint64_t size) {
	if (size == 0) {
		return;
	}
	NotePages(address, size);
	const uint64_t first = address >> 12u, last = (address + size - 1) >> 12u;
	for (auto& entry: m_pages) {
		const uint64_t p = entry.page >> 12u;
		if (p >= first && p <= last) {
			entry.poisoned = true;
		}
	}
}

// v495 W4 "stampval" / KYTY_STAMP_VALIDATE=1: pages whose clean stamps are unchanged since the
// scanner noted them skip the GPU-dirty questions (cleanStamp.h); bytes are compared as always.
// KYTY_STAMP_VERIFY=1: both ways, the old answer is used, disagreements counted ([stamp-verify]).
static bool StampValidateOn() {
	static const bool always = [] {
		const char* value = KYTY_ENV("KYTY_STAMP_VALIDATE");
		return value != nullptr && value[0] == '1';
	}();
	return always || SyncToggle::StampValidate();
}
static bool StampVerify() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_STAMP_VERIFY");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

// Page by page: a page that is GPU-clean as a whole is compared straight from its backing bytes
// (one dirty-range query per page, as the walk's page cache does); otherwise the range's bytes are
// read with the exact clean read.
bool ReadSet::Validate() const {
	const CpuCost::Phase cpu_phase_("DrawPrep::ReadSet::Validate");
	KYTY_PROFILER_BLOCK("DrawPrep::Validate");
	const bool stamps = StampValidateOn() && !m_pages.empty() && !DrawPipe::Enabled();
	if (!StampVerify()) {
		return ValidateImpl(stamps, nullptr, nullptr);
	}
	struct Stats {
		uint64_t checks = 0, unsafe = 0, lost = 0, fast = 0, slow = 0;
		std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
	};
	static thread_local Stats st;
	const bool fast_answer = ValidateImpl(true, &st.fast, &st.slow);
	const bool old_answer  = ValidateImpl(false, nullptr, nullptr);
	st.checks++;
	if (fast_answer && !old_answer) st.unsafe++;
	if (!fast_answer && old_answer) st.lost++;
	if (const auto now = std::chrono::steady_clock::now(); now - st.last >= std::chrono::seconds(10)) {
		std::fprintf(stderr,
		             "[stamp-verify] 10 s: validations %llu, stamps said valid but the old check not %llu, "
		             "the reverse %llu | pages by stamp %llu, asked %llu\n",
		             static_cast<unsigned long long>(st.checks), static_cast<unsigned long long>(st.unsafe),
		             static_cast<unsigned long long>(st.lost), static_cast<unsigned long long>(st.fast),
		             static_cast<unsigned long long>(st.slow));
		st      = {};
		st.last = now;
	}
	return old_answer;
}

bool ReadSet::ValidateImpl(bool use_stamps, uint64_t* fast_pages, uint64_t* slow_pages) const {
	constexpr uint64_t PageSize = 4096;
	struct Page {
		uint64_t       page    = UINT64_MAX;
		const uint8_t* backing = nullptr;
		bool           stamped = false; // the stamps say: as clean as when the scanner read it
	};
	std::array<Page, 8> pages {};
	size_t              next = 0;
	const auto map = [&](uint64_t page) -> const Page& {
		for (const auto& entry: pages) {
			if (entry.page == page) {
				return entry;
			}
		}
		auto& slot = pages[next++ % pages.size()];
		slot       = {page, nullptr, false};
		if (use_stamps) {
			for (const auto& noted: m_pages) {
				if (noted.page == page) {
					slot.stamped = !noted.poisoned && noted.stamp == CleanStamp::Capture(page);
					break;
				}
			}
		}
		if (slot.stamped) {
			if (fast_pages != nullptr) (*fast_pages)++;
			slot.backing = LibKernel::Memory::FindBackingUnchecked(page, PageSize);
		} else {
			if (slow_pages != nullptr) (*slow_pages)++;
			const CpuCost::Phase clean_phase_("Validate::CleanQuery"); // v495 diagnostics
			slot.backing = LibKernel::Memory::FindGpuCleanBacking(page, PageSize);
		}
		return slot;
	};
	thread_local std::vector<uint8_t> current;
	for (const auto& range: m_ranges) {
		const uint8_t* expected = m_bytes.data() + range.offset;
		uint64_t       address  = range.address;
		uint64_t       left     = range.size;
		while (left != 0) {
			const uint64_t page    = address & ~(PageSize - 1u);
			const uint64_t in_page = std::min<uint64_t>(left, page + PageSize - address);
			const auto&    entry   = map(page);
			if (entry.backing != nullptr) {
				if (std::memcmp(entry.backing + (address - page), expected, in_page) != 0) {
					return false;
				}
			} else {
				if (current.size() < in_page) {
					current.resize(in_page);
				}
				const CpuCost::Phase exact_phase_("Validate::ExactRead"); // v495 diagnostics
				// A stamped page: the scanner read this sub-range clean and nothing changed the
				// page's GPU-dirty state since, so the plain backing read is the clean read.
				const bool read = entry.stamped
				                      ? LibKernel::Memory::TryReadBacking(address, current.data(), in_page)
				                      : LibKernel::Memory::TryReadGpuCleanBacking(address, current.data(), in_page);
				if (!read || std::memcmp(current.data(), expected, in_page) != 0) {
					return false;
				}
			}
			address += in_page;
			expected += in_page;
			left -= in_page;
		}
	}
	return true;
}

void SetCurrent(const Key& key) {
	t_current     = key;
	t_has_current = true;
	g_progress[key.queue % MaxQueues].store((key.seq << 24u) | (key.ordinal & 0xffffffu),
	                                        std::memory_order_relaxed);
}

void ClearCurrent() {
	t_has_current = false;
}

const Key* Current() {
	return t_has_current ? &t_current : nullptr;
}

Key GpuProgress(uint32_t queue) {
	const auto packed = g_progress[queue % MaxQueues].load(std::memory_order_relaxed);
	return {.queue   = queue,
	        .seq     = packed >> 24u,
	        .ordinal = static_cast<uint32_t>(packed & 0xffffffu)};
}

void Publish(PacketResult&& result) {
	auto&            store = GetStore();
	std::unique_lock lock(store.mutex);
	// While the GPU thread is far behind, wait for it a little; a result that does not fit is
	// dropped (the GPU thread walks that draw itself), so the scanner never waits for good.
	auto& pending = store.pending[result.key.queue % MaxQueues];
	for (int i = 0; i < 100 && pending.size() >= MaxPending; i++) {
		store.space.wait_for(lock, std::chrono::milliseconds(1));
	}
	if (pending.size() >= MaxPending) {
		return;
	}
	pending.push_back(std::move(result));
}

void Recycle(PacketResult& result) {
	auto&           store = GetStore();
	std::lock_guard lock(store.mutex);
	if (!store.recycled.empty()) {
		result = std::move(store.recycled.back());
		store.recycled.pop_back();
	}
	result.key         = {};
	result.stage_count = 0;
	for (auto& stage: result.stages) {
		stage.ok       = false;
		stage.consumed = false;
	}
}

namespace {
// v493 "takecache": the packet the last Take found for this key. Only this thread pops the pending
// deque (under the mutex, below), and the scanner's push_back keeps references to elements valid,
// so the packet stays where it is until this thread pops it.
thread_local Key           t_cached_key {};
thread_local PacketResult* t_cached_packet = nullptr;

StageResult* FindStage(PacketResult& packet, uint32_t stage) {
	for (uint32_t i = 0; i < packet.stage_count; i++) {
		auto& result = packet.stages[i];
		if (result.ok && result.stage == stage) {
			return &result;
		}
	}
	return nullptr;
}
} // namespace

StageResult* Take(uint32_t stage) {
	KYTY_PROFILER_BLOCK("DrawPrep::Take");
	const auto* key = Current();
	Add(Counter::Takes);
	if (key == nullptr) {
		Add(Counter::MissNone);
		return nullptr;
	}
	if (t_cached_packet != nullptr && t_cached_key == *key && SyncToggle::TakeCache()) {
		if (auto* result = FindStage(*t_cached_packet, stage); result != nullptr) {
			return result;
		}
		Add(Counter::MissNone);
		return nullptr;
	}
	auto&           store   = GetStore();
	std::lock_guard lock(store.mutex);
	auto&           pending = store.pending[key->queue % MaxQueues];
	bool            popped = false;
	while (!pending.empty() && pending.front().key.Before(*key)) {
		if (store.recycled.size() < MaxRecycled) {
			store.recycled.push_back(std::move(pending.front()));
		}
		pending.pop_front();
		popped = true;
	}
	if (popped) {
		t_cached_packet = nullptr; // it may have been one of those popped
		store.space.notify_one();
	}
	if (pending.empty()) {
		Add(Counter::MissNone);
		return nullptr;
	}
	auto& front = pending.front();
	if (front.key.seq != key->seq || front.key.ordinal != key->ordinal ||
	    front.key.packet != key->packet) {
		Add(Counter::MissNone);
		return nullptr;
	}
	t_cached_key    = *key;
	t_cached_packet = &front;
	// The deque keeps references stable across the scanner's push_back; only this thread pops, so
	// the result stays valid until the next Take.
	if (auto* result = FindStage(front, stage); result != nullptr) {
		return result;
	}
	Add(Counter::MissNone);
	return nullptr;
}

void Add(Counter counter, uint64_t value) {
	g_counters[static_cast<size_t>(counter)].fetch_add(value, std::memory_order_relaxed);
}

void LogCountersIfDue() {
	static std::chrono::steady_clock::time_point last {};
	static std::array<uint64_t, static_cast<size_t>(Counter::Count)> previous {};
	const auto now = std::chrono::steady_clock::now();
	if (last.time_since_epoch().count() == 0) {
		last = now;
		return;
	}
	if (now - last < std::chrono::seconds(10)) {
		return;
	}
	last = now;
	std::array<uint64_t, static_cast<size_t>(Counter::Count)> delta {};
	for (size_t i = 0; i < delta.size(); i++) {
		const auto value = g_counters[i].load(std::memory_order_relaxed);
		delta[i]         = value - previous[i];
		previous[i]      = value;
	}
	const auto c = [&](Counter counter) { return static_cast<unsigned long long>(delta[static_cast<size_t>(counter)]); };
	// KYTY_DRAWPREP_STATS=1 prints the line without the full diagnostics, which change the shader
	// cache key and so the timing being measured.
	static const bool to_stderr = Common::FpsLogDiagnostics() || [] {
		const char* env = KYTY_ENV("KYTY_DRAWPREP_STATS");
		return env != nullptr && env[0] == '1';
	}();
	if (to_stderr) {
		std::fprintf(stderr,
		             "[draw-prep] 10 s: scanned %llu prepared %llu skip behind %llu unknown %llu "
		             "unsupported %llu noentry %llu walkfail %llu tainted %llu (indirect %llu "
		             "context %llu) takes %llu used %llu miss none %llu entry %llu inputs %llu reads %llu\n",
		             c(Counter::Scanned), c(Counter::Prepared), c(Counter::SkipBehind),
		             c(Counter::SkipUnknownPair), c(Counter::SkipUnsupported), c(Counter::SkipNoEntry),
		             c(Counter::FailWalk), c(Counter::Tainted), c(Counter::TaintIndirect),
		             c(Counter::TaintContext), c(Counter::Takes), c(Counter::Used) + c(Counter::Reused),
		             c(Counter::MissNone), c(Counter::MissEntry), c(Counter::MissInputs),
		             c(Counter::MissReads));
	}
	LOGF("DrawPrep (10 s): scanned %llu, prepared %llu stages, skipped behind %llu / unknown pair "
	     "%llu / unsupported %llu / no entry %llu, walk failed %llu, tainted %llu (indirect %llu, "
	     "context %llu); GPU takes %llu, "
	     "used %llu (again %llu), miss none %llu / entry %llu / inputs %llu / reads %llu; verify "
	     "%llu checks, "
	     "%llu mismatches\n",
	     c(Counter::Scanned), c(Counter::Prepared), c(Counter::SkipBehind),
	     c(Counter::SkipUnknownPair), c(Counter::SkipUnsupported), c(Counter::SkipNoEntry),
	     c(Counter::FailWalk), c(Counter::Tainted), c(Counter::TaintIndirect),
	     c(Counter::TaintContext), c(Counter::Takes), c(Counter::Used) + c(Counter::Reused),
	     c(Counter::Reused), c(Counter::MissNone), c(Counter::MissEntry), c(Counter::MissInputs),
	     c(Counter::MissReads),
	     c(Counter::VerifyChecks), c(Counter::VerifyMismatches));
}

void NoteGoodPair(uint64_t vs_addr, uint64_t ps_addr) {
	thread_local std::unordered_set<uint64_t> known;
	const auto                                key = PairKey(vs_addr, ps_addr);
	// v445o (KYTY_TIMERS_CUT): the pair of the call before is in `known` (noted below whatever
	// the cut's state): no second lookup for a run of draws with one pair.
	constinit thread_local uint64_t last_key   = 0;
	constinit thread_local bool     last_valid = false;
	if (last_valid && key == last_key && SyncToggle::TimersCut()) {
		SyncToggle::Bump(SyncToggle::Hits().pair_memo);
		return;
	}
	SyncToggle::Bump(SyncToggle::Hits().pair_set);
	if (!known.insert(key).second) {
		last_key   = key;
		last_valid = true;
		return;
	}
	last_key   = key;
	last_valid = true;
	auto&           pairs = GetGoodPairs();
	std::unique_lock lock(pairs.mutex);
	pairs.pairs.insert(key);
	pairs.vertex.insert(vs_addr);
	pairs.pixel.insert(ps_addr);
}

bool Loose() {
	static const bool on = [] {
		const char* value = KYTY_ENV("KYTY_PREP_LOOSE");
		return value == nullptr || value[0] != '0';
	}();
	static const bool ab = SyncToggle::AbNamed("preploose");
	return on && (!ab || SyncToggle::State().load(std::memory_order_relaxed));
}

void NoteUnknownPair(uint64_t vs_addr, uint64_t ps_addr, uint64_t vs_hash, uint64_t ps_hash) {
	static const bool log = [] {
		const char* value = KYTY_ENV("KYTY_DRAWPREP_STATS");
		return value != nullptr && value[0] == '1';
	}();
	if (!log) return;
	struct Row { uint64_t vs = 0, ps = 0, count = 0, loose = 0, vs_known = 0, ps_known = 0; };
	static std::unordered_map<uint64_t, Row> rows; // the scanner thread only
	static auto                              last = std::chrono::steady_clock::now();
	auto&                                    row  = rows[PairKey(vs_addr, ps_addr)];
	row.vs = vs_hash;
	row.ps = ps_hash;
	row.count++;
	{
		auto&            pairs = GetGoodPairs();
		std::shared_lock lock(pairs.mutex);
		row.vs_known += pairs.vertex.contains(vs_addr) ? 1 : 0;
		row.ps_known += pairs.pixel.contains(ps_addr) ? 1 : 0;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - last < std::chrono::seconds(10)) return;
	last = now;
	std::vector<Row> list;
	for (const auto& [k, r]: rows) list.push_back(r);
	std::sort(list.begin(), list.end(), [](const Row& a, const Row& b) { return a.count > b.count; });
	std::fprintf(stderr, "[prep-unknown] 10 s: %zu pairs\n", list.size());
	for (size_t i = 0; i < list.size() && i < 12; i++) {
		std::fprintf(stderr, "[prep-unknown] vs %016llx ps %016llx: %llu (vs known %llu, ps known %llu)\n",
		             (unsigned long long)list[i].vs, (unsigned long long)list[i].ps, (unsigned long long)list[i].count,
		             (unsigned long long)list[i].vs_known, (unsigned long long)list[i].ps_known);
	}
	rows.clear();
}

bool IsGoodPair(uint64_t vs_addr, uint64_t ps_addr) {
	auto&            pairs = GetGoodPairs();
	std::shared_lock lock(pairs.mutex);
	return pairs.pairs.contains(PairKey(vs_addr, ps_addr)) || // w282
	       (Loose() && pairs.vertex.contains(vs_addr) && pairs.pixel.contains(ps_addr));
}

} // namespace Libs::Graphics::DrawPrep
