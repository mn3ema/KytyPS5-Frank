// w200: [mem-map], every 2 minutes, on a thread of its own: what the process's memory consists of, by kind and size of
// region (Mac, 12-25: 10 GB of PC memory gone in 35 minutes of play, and the log did not say to whom).
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>

namespace Libs::Graphics {

void MemMapReport() {
#ifdef _WIN32
	static std::atomic<uint32_t> calls {0};
	static std::atomic<bool>     running {false};
	if (calls.fetch_add(1) % 4 != 0 || running.exchange(true)) {
		return;
	}
	std::thread([] {
		static const char* const names[7]  = {"<1M", "1-4M", "4-16M", "16-64M", "64-256M", "256M-1G", ">1G"};
		static const uint64_t    limits[6] = {1ull << 20, 4ull << 20, 16ull << 20, 64ull << 20, 256ull << 20, 1ull << 30};
		uint64_t bytes[3][7] = {}, count[3][7] = {}, combined = 0, combined_count = 0;
		uint64_t owner = 0, owner_bytes = 0, owner_combined = 0;
		int      owner_kind = 0;
		const auto close = [&] {
			if (owner_bytes == 0) return;
			int c = 0;
			while (c < 6 && owner_bytes > limits[c]) c++;
			bytes[owner_kind][c] += owner_bytes;
			count[owner_kind][c]++;
			if (owner_combined != 0) {
				combined += owner_combined;
				combined_count++;
			}
			owner_bytes = owner_combined = 0;
		};
		MEMORY_BASIC_INFORMATION info {};
		for (uint64_t at = 0; at < (1ull << 47) && VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof(info)) == sizeof(info);) {
			const auto base = reinterpret_cast<uint64_t>(info.AllocationBase);
			if (info.State == MEM_COMMIT) {
				const int kind = info.Type == MEM_PRIVATE ? 0 : info.Type == MEM_MAPPED ? 1 : 2;
				if (base != owner || kind != owner_kind) {
					close();
					owner      = base;
					owner_kind = kind;
				}
				owner_bytes += info.RegionSize;
				if (kind == 0 && (info.Protect & PAGE_WRITECOMBINE) != 0) owner_combined += info.RegionSize;
			}
			at = reinterpret_cast<uint64_t>(info.BaseAddress) + info.RegionSize;
		}
		close();
		PROCESS_MEMORY_COUNTERS_EX counters {};
		GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters));
		std::string text;
		char        part[96];
		for (int k = 0; k < 2; k++) {
			text += k == 0 ? " private" : " | mapped";
			for (int c = 0; c < 7; c++) {
				if (count[k][c] == 0) continue;
				std::snprintf(part, sizeof(part), " %s:%lluMB/%llu", names[c], static_cast<unsigned long long>(bytes[k][c] >> 20u),
				              static_cast<unsigned long long>(count[k][c]));
				text += part;
			}
		}
		std::fprintf(stderr, "[mem-map] process %llu MB, working set %llu MB, write-combined %llu MB in %llu |%s\n",
		             static_cast<unsigned long long>(counters.PrivateUsage >> 20u), static_cast<unsigned long long>(counters.WorkingSetSize >> 20u),
		             static_cast<unsigned long long>(combined >> 20u), static_cast<unsigned long long>(combined_count), text.c_str());
		running = false;
	}).detach();
#endif
}

} // namespace Libs::Graphics
