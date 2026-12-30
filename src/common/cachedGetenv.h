#ifndef EMULATOR_SRC_COMMON_CACHEDGETENV_H_
#define EMULATOR_SRC_COMMON_CACHEDGETENV_H_

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>

namespace Common {

// A snapshot of the process environment, taken by FreezeEnvironment() once main() has finished
// setting its defaults (_putenv_s); lookups after that take no lock. Before the freeze every lookup
// is std::getenv. KYTY_GETENV_UNCACHED=1 never freezes.
struct CachedGetenvHash {
	using is_transparent = void;
	size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view> {}(s); }
};
using CachedGetenvTable = std::unordered_map<std::string, std::string, CachedGetenvHash, std::equal_to<>>;

inline std::atomic<const CachedGetenvTable*>& CachedGetenvTablePtr() {
	static std::atomic<const CachedGetenvTable*> table {nullptr};
	return table;
}

inline bool CachedGetenvFrozen() { return CachedGetenvTablePtr().load(std::memory_order_acquire) != nullptr; }

// Call once, from the main thread, after the last _putenv_s.
inline void FreezeEnvironment() {
	const char* u = std::getenv("KYTY_GETENV_UNCACHED");
	if (u != nullptr && u[0] == '1') return;
	if (CachedGetenvFrozen()) return;
	auto* t = new CachedGetenvTable();
	(void)std::getenv("PATH"); // the CRT builds its narrow environment on first use
	for (char** e = _environ; e != nullptr && *e != nullptr; ++e) {
		const std::string_view kv(*e);
		const auto             eq = kv.find('=');
		if (eq == 0 || eq == std::string_view::npos) continue;
		t->emplace(std::string(kv.substr(0, eq)), std::string(kv.substr(eq + 1)));
	}
	CachedGetenvTablePtr().store(t, std::memory_order_release);
}

inline const char* CachedGetenv(const char* name) {
	if (name == nullptr) return nullptr;
	const auto* table = CachedGetenvTablePtr().load(std::memory_order_acquire);
	if (table == nullptr) return std::getenv(name);
	const auto it = table->find(std::string_view(name));
	return it == table->end() ? nullptr : it->second.c_str();
}

} // namespace Common

// One lookup per call site once the environment is frozen (before the freeze: a plain lookup).
#define KYTY_ENV(name)                                                                                    \
	([]() -> const char* {                                                                                \
		static std::atomic<int>         kyty_env_state {0};                                               \
		static std::atomic<const char*> kyty_env_value {nullptr};                                         \
		if (kyty_env_state.load(std::memory_order_acquire) != 0) return kyty_env_value.load(std::memory_order_relaxed); \
		const char* v = ::Common::CachedGetenv(name);                                                    \
		if (::Common::CachedGetenvFrozen()) {                                                             \
			kyty_env_value.store(v, std::memory_order_relaxed);                                           \
			kyty_env_state.store(1, std::memory_order_release);                                           \
		}                                                                                                 \
		return v;                                                                                         \
	}())

#endif // EMULATOR_SRC_COMMON_CACHEDGETENV_H_
