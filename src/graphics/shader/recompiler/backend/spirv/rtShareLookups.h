#pragma once
// w161: a pass over a finished callable's SPIR-V. The slim lookups (LoadBdaDword with KYTY_RT_SLIM=1) of
// neighbouring dwords share one page lookup: the group's lowest address is looked up once, its members are
// read at constant distances from it, and only a group that crosses a page takes a second path.
#include <algorithm>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace RtShare {

struct Stats {
	uint32_t lookups = 0, groups = 0, shared = 0, skipped_blocks = 0;
};

struct Options {
	uint32_t max_members  = 16;
	uint32_t max_distance = 1500; // instructions between a group's first and last member
	uint32_t max_span     = 4096; // bytes
	bool     measure_common = false; // size measurements only: the page-crossing path is taken out
};

class Pass {
public:
	explicit Pass(std::vector<uint32_t>& words, Options options): m_words(words), m_opt(options) {}

	Stats Run() {
		if (!Parse()) return m_stats;
		FindLookups();
		MakeGroups();
		if (m_groups.empty()) return m_stats;
		Rewrite();
		return m_stats;
	}

private:
	using Ins = std::vector<uint32_t>;
	enum : uint32_t {
		ExtInst = 12, TypeBool = 20, TypeInt = 21, TypePointer = 32, ConstantTrue = 41, ConstantFalse = 42, Constant = 43,
		Function = 54, FunctionEnd = 56, FunctionCall = 57, Load = 61, Store = 62, AccessChain = 65, UConvert = 113,
		ConvertUToPtr = 120, Bitcast = 124, IAdd = 128, ISub = 130, LogicalOr = 166, LogicalAnd = 167, LogicalNot = 168, Select = 169,
		IEqual = 170, UGreaterThan = 172, UGreaterThanEqual = 174, ULessThan = 176, ShiftRightLogical = 194, BitwiseOr = 197, BitwiseAnd = 199,
		Phi = 245, LoopMerge = 246, SelectionMerge = 247, Label = 248, Branch = 249, BranchConditional = 250
	};
	static uint32_t Op(const Ins& i) { return i[0] & 0xffffu; }

	struct Lookup {
		size_t   pointer = 0, load = 0, result = 0, store = 0, umax = 0; // instruction indices
		uint32_t block = 0, missing = 0, table = 0, entry = 0, address = 0, page = 0;
		std::vector<uint32_t> guards;
		std::vector<uint32_t> root; // value numbers of the address's terms
		uint32_t inner = 0;         // the address without its guards
		uint32_t dynamic = 0;       // a small varying distance (a formatted component's dword), 0: none
		bool     masked = false;
		uint64_t delta = 0;
	};
	struct Group {
		std::vector<Lookup> members; // in program order
		uint64_t min = 0, max = 0;
	};

	bool Parse() {
		if (m_words.size() < 5 || m_words[0] != 0x07230203u) return false;
		m_bound = m_words[3];
		for (size_t i = 5; i < m_words.size();) {
			const uint32_t n = m_words[i] >> 16u;
			if (n == 0 || i + n > m_words.size()) return false;
			m_ins.emplace_back(m_words.begin() + static_cast<ptrdiff_t>(i), m_words.begin() + static_cast<ptrdiff_t>(i + n));
			i += n;
		}
		uint32_t block = 0;
		m_block.resize(m_ins.size());
		for (size_t i = 0; i < m_ins.size(); i++) {
			const auto& s = m_ins[i];
			switch (Op(s)) {
				case TypeBool: m_bool = s[1]; m_types.insert(s[1]); break;
				case TypeInt:
					if (s[2] == 32 && s[3] == 0) m_u32 = s[1];
					if (s[2] == 64 && s[3] == 0) m_u64 = s[1];
					break;
				case TypePointer: m_pointer_class[s[1]] = s[2]; break;
				case ConstantTrue: m_true = s[2]; break;
				case Constant:
					if (s[1] == m_u32) { m_const[s[2]] = s[3]; m_const_u32.emplace(s[3], s[2]); }
					if (s[1] == m_u64) {
						const uint64_t v = s[3] | (static_cast<uint64_t>(s[4]) << 32u);
						m_const[s[2]] = v; m_const_u64.emplace(v, s[2]);
					}
					break;
				case Function: if (m_first_function == 0) m_first_function = i; break;
				case Label: block = s[1]; break;
				default: break;
			}
			m_block[i] = block;
			if (HasResult(s)) m_def[s[2]] = i;
			if (Op(s) == LoopMerge) m_loop_header.insert(block);
			for (size_t w = 1; w < s.size(); w++) if (Op(s) == Store && w == 1) m_stores[s[1]].push_back(i);
		}
		return m_u32 != 0 && m_u64 != 0 && m_bool != 0 && m_first_function != 0;
	}

	// Only the ops this pass looks through; every one of them is <type> <result>.
	static bool HasResult(const Ins& s) {
		const uint32_t o = Op(s);
		return s.size() >= 3 && (o == ExtInst || o == ConstantTrue || o == ConstantFalse || o == Constant || o == Load || o == FunctionCall ||
		                         o == AccessChain || (o >= 77 && o <= 84) || (o >= 109 && o <= 215 && o != 0) || o == Phi || o == 59);
	}
	const Ins* Def(uint32_t id) const {
		const auto it = m_def.find(id);
		return it != m_def.end() ? &m_ins[it->second] : nullptr;
	}
	bool IsConst(uint32_t id, uint64_t& value) const {
		const auto it = m_const.find(id);
		if (it == m_const.end()) return false;
		value = it->second;
		return true;
	}
	// A value number: the same for two ids that are the same pure operation on the same values.
	uint32_t Number(uint32_t id, int depth = 0) {
		if (const auto it = m_number.find(id); it != m_number.end()) return it->second;
		const auto* s = Def(id);
		uint32_t    n = id;
		if (s != nullptr && depth < 200) {
			const uint32_t o = Op(*s);
			if (o >= 109 && o <= 205 && o != 121) {
				std::vector<uint32_t> key {o, (*s)[1]};
				for (size_t w = 3; w < s->size(); w++) key.push_back(Number((*s)[w], depth + 1));
				n = m_values.emplace(key, id).first->second;
			}
		}
		m_number[id] = n;
		return n;
	}

	void FindLookups() {
		for (size_t i = m_first_function; i < m_ins.size(); i++) {
			const auto& s = m_ins[i];
			if (Op(s) != ConvertUToPtr) continue;
			Lookup      l;
			const auto* sel = Def(s[3]);
			if (sel == nullptr || Op(*sel) != Select) continue;
			l.missing = (*sel)[3];
			l.table   = (*sel)[4];
			const auto* host = Def((*sel)[5]);
			if (host == nullptr || Op(*host) != IAdd) continue;
			l.entry            = (*host)[3];
			const auto* entry  = Def(l.entry);
			const auto* offset = Def((*host)[4]);
			const auto* miss   = Def(l.missing);
			if (entry == nullptr || offset == nullptr || miss == nullptr || Op(*entry) != Load || Op(*offset) != BitwiseAnd ||
			    Op(*miss) != IEqual || (*miss)[3] != l.entry) continue;
			uint64_t mask = 0;
			if (!IsConst((*offset)[4], mask) || (mask & (mask + 1)) != 0) continue;
			m_page_size    = mask + 1;
			l.address      = (*offset)[3];
			const auto* chain = Def((*entry)[3]);
			if (chain == nullptr || Op(*chain) != AccessChain) continue;
			l.page    = chain->back();
			l.pointer = i;
			// load, then select(missing, 0, load); before them the noted page's store.
			if (i + 2 >= m_ins.size()) continue;
			const auto& load = m_ins[i + 1];
			const auto& res  = m_ins[i + 2];
			if (Op(load) != Load || load[3] != s[2] || load.size() != 6 || load[4] != 2u) continue; // Aligned only
			if (Op(res) != Select || res[3] != l.missing || res[5] != load[2]) continue;
			l.load   = i + 1;
			l.result = i + 2;
			bool found = false;
			for (size_t k = i; k > m_def[l.missing] && !found; k--) {
				if (Op(m_ins[k]) == Store) {
					const auto* m = Def(m_ins[k][2]);
					if (m != nullptr && Op(*m) == Select && (*m)[1] == m_u32) { l.store = k; l.umax = m_def[m_ins[k][2]]; found = true; }
				}
			}
			if (!found) continue;
			l.block = m_block[i];
			Decompose(l);
			m_lookups.push_back(std::move(l));
		}
		m_stats.lookups = static_cast<uint32_t>(m_lookups.size());
	}

	static constexpr uint64_t DynamicMax = 28;

	// (x & 0xff) >> 5 << 2, widened: the dword a format's component lies in, 0 to 28.
	bool IsDynamic(uint32_t id) const {
		uint64_t    v = 0;
		const auto* s = Def(id);
		if (s == nullptr || Op(*s) != UConvert) return false;
		s = Def((*s)[3]);
		if (s == nullptr || Op(*s) != 196u || !IsConst((*s)[4], v) || v != 2) return false; // ShiftLeftLogical
		s = Def((*s)[3]);
		if (s == nullptr || Op(*s) != ShiftRightLogical || !IsConst((*s)[4], v) || v != 5) return false;
		s = Def((*s)[3]);
		return s != nullptr && Op(*s) == BitwiseAnd && IsConst((*s)[4], v) && v <= 0xffu;
	}

	void Terms(Lookup& l, uint32_t id, int depth) {
		uint64_t    v = 0;
		const auto* s = Def(id);
		if (IsConst(id, v) && (v & 3u) == 0) {
			l.delta += v;
		} else if (s != nullptr && Op(*s) == IAdd && (*s)[1] == m_u64 && depth < 32) {
			Terms(l, (*s)[3], depth + 1);
			Terms(l, (*s)[4], depth + 1);
		} else if (l.dynamic == 0 && IsDynamic(id)) {
			l.dynamic = id;
		} else {
			l.root.push_back(Number(id));
		}
	}

	void Decompose(Lookup& l) {
		uint32_t id = l.address;
		uint64_t v  = 0;
		const Ins* s = Def(id);
		while (s != nullptr && Op(*s) == Select && IsConst((*s)[5], v) && v == 0) {
			l.guards.push_back((*s)[3]);
			id = (*s)[4];
			s  = Def(id);
		}
		l.inner = id;
		while (s != nullptr && Op(*s) == BitwiseAnd && IsConst((*s)[4], v) && (v == ~uint64_t {0} || v == ~uint64_t {3})) {
			l.masked |= v == ~uint64_t {3};
			id = (*s)[3];
			s  = Def(id);
		}
		Terms(l, id, 0);
		if (l.masked && l.dynamic != 0) { // not a shape the emitter makes: on its own
			l.root.push_back(l.dynamic);
			l.dynamic = 0;
		}
		std::sort(l.root.begin(), l.root.end());
		l.root.push_back(l.masked ? 1u : 0u);
	}

	bool Barrier(const Ins& s) const {
		const uint32_t o = Op(s);
		if (o == FunctionCall || (o >= 224 && o <= 242) || o == 63 || o == 99 || o == 4446 || o == 4445) return true;
		if (o == Store) {
			const auto* p = Def(s[1]);
			if (p == nullptr) return true;
			const auto c = m_pointer_class.find((*p)[1]);
			return c == m_pointer_class.end() || (c->second != 6u && c->second != 7u); // Private, Function
		}
		return false;
	}

	void MakeGroups() {
		std::map<std::vector<uint32_t>, Group> open;
		const auto flush = [&](Group& g) {
			if (g.members.size() >= 2) {
				m_stats.groups++;
				m_stats.shared += static_cast<uint32_t>(g.members.size());
				m_groups.push_back(std::move(g));
			}
			g = {};
		};
		size_t next = 0;
		for (size_t i = m_first_function; i < m_ins.size(); i++) {
			if (Op(m_ins[i]) == Label || Barrier(m_ins[i])) {
				for (auto& [k, g]: open) flush(g);
				open.clear();
			}
			while (next < m_lookups.size() && m_lookups[next].pointer < i) next++;
			if (next >= m_lookups.size() || m_lookups[next].pointer != i) continue;
			const auto& l = m_lookups[next];
			if (m_loop_header.contains(l.block)) { m_stats.skipped_blocks++; continue; }
			auto& g = open[l.root];
			if (!g.members.empty()) {
				const uint64_t lo = std::min(g.min, l.delta), hi = std::max(g.max, l.delta);
				if (g.members.size() >= m_opt.max_members || i - g.members.front().pointer > m_opt.max_distance || hi - lo > m_opt.max_span) flush(g);
			}
			if (l.dynamic != 0 && !g.members.empty() && m_def[l.dynamic] > g.members.front().pointer && !Hoist(l.dynamic, g)) flush(g);
			if (g.members.empty()) { g.min = l.delta; g.max = l.delta; }
			g.min = std::min(g.min, l.delta);
			g.max = std::max(g.max, l.delta);
			g.members.push_back(l);
		}
		for (auto& [k, g]: open) flush(g);
	}

	// Whether the varying distance `id` can be made at the group's first member: pure operations only on
	// what is there. They are noted, and cloned ahead of it by Rewrite.
	bool Hoist(uint32_t id, const Group& g) {
		const auto it = m_def.find(id);
		if (it == m_def.end()) return true; // a parameter, a type or the like
		if (it->second < g.members.front().pointer) return true;
		const auto& s = m_ins[it->second];
		const auto  o = Op(s);
		if (o < 109 || o > 205 || o == ConvertUToPtr) return false;
		for (size_t w = 3; w < s.size(); w++) if (!Hoist(s[w], g)) return false;
		return true;
	}
	// `id` as made ahead of instruction `at`: itself, or clones of what makes it.
	uint32_t Early(std::vector<Ins>& out, uint32_t id, size_t at, std::unordered_map<uint32_t, uint32_t>& made) {
		const auto it = m_def.find(id);
		if (it == m_def.end() || it->second < at) return id;
		if (const auto m = made.find(id); m != made.end()) return m->second;
		auto s = m_ins[it->second];
		for (size_t w = 3; w < s.size(); w++) s[w] = Early(out, s[w], at, made);
		s[2] = New();
		out.push_back(s);
		return made[id] = s[2];
	}
	uint32_t New() { return m_bound++; }
	uint32_t U64(uint64_t v) {
		if (const auto it = m_const_u64.find(v); it != m_const_u64.end()) return it->second;
		const auto id = New();
		m_new_constants.push_back({(5u << 16u) | Constant, m_u64, id, static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32u)});
		m_const_u64[v] = id;
		return id;
	}
	uint32_t U32(uint32_t v) {
		if (const auto it = m_const_u32.find(v); it != m_const_u32.end()) return it->second;
		const auto id = New();
		m_new_constants.push_back({(4u << 16u) | Constant, m_u32, id, v});
		m_const_u32[v] = id;
		return id;
	}
	uint32_t True() {
		if (m_true == 0) { m_true = New(); m_new_constants.push_back({(3u << 16u) | ConstantTrue, m_bool, m_true}); }
		return m_true;
	}
	static Ins Make(uint32_t op, std::initializer_list<uint32_t> operands) {
		Ins s {static_cast<uint32_t>((operands.size() + 1u) << 16u) | op};
		s.insert(s.end(), operands);
		return s;
	}
	static uint32_t Emit(std::vector<Ins>& out, uint32_t op, uint32_t type, uint32_t id, std::initializer_list<uint32_t> operands) {
		Ins s {static_cast<uint32_t>((operands.size() + 3u) << 16u) | op, type, id};
		s.insert(s.end(), operands);
		out.push_back(std::move(s));
		return id;
	}

	// The template's lookup of `address`: clones what lies between its address and `entry`/`missing`/`page`.
	struct Page { uint32_t entry, missing, page; };
	Page CloneLookup(std::vector<Ins>& out, const Lookup& t, uint32_t address) {
		std::unordered_map<uint32_t, uint32_t> map {{t.address, address}};
		std::vector<size_t>                    order;
		const auto visit = [&](auto&& self, uint32_t id) -> bool {
			if (map.contains(id)) return true;
			const auto it = m_def.find(id);
			if (it == m_def.end() || it->second < m_first_function) return false;
			const auto& s = m_ins[it->second];
			if (Op(s) == Phi || Op(s) == FunctionCall) return false;
			bool depends = false;
			for (size_t w = 3; w < s.size(); w++) {
				if (Op(s) == Load && w > 3) break;
				depends |= self(self, s[w]);
			}
			if (depends) { map[id] = New(); order.push_back(it->second); }
			return depends;
		};
		visit(visit, t.missing);
		visit(visit, t.page);
		for (const auto at: order) {
			auto s = m_ins[at];
			s[2]   = map[s[2]];
			for (size_t w = 3; w < s.size(); w++) {
				if (Op(s) == Load && w > 3) break;
				if (const auto it = map.find(s[w]); it != map.end()) s[w] = it->second;
			}
			out.push_back(std::move(s));
		}
		return {map.at(t.entry), map.at(t.missing), map.at(t.page)};
	}

	void Rewrite() {
		std::map<size_t, std::vector<Ins>>   before;  // new instructions ahead of an old one
		std::map<size_t, uint32_t>           split;   // after `before`: the block now ends in this label
		std::unordered_map<size_t, Ins>      replace;
		std::unordered_set<size_t>           drop;
		std::unordered_map<uint32_t, uint32_t> renamed; // block -> its last part
		std::sort(m_groups.begin(), m_groups.end(), [](const auto& a, const auto& b) { return a.members.front().pointer < b.members.front().pointer; });
		for (auto& g: m_groups) {
			const auto& first = g.members.front();
			auto&       out   = before[first.pointer];
			const auto  block = renamed.contains(first.block) ? renamed[first.block] : first.block;
			uint32_t base = first.inner;
			if (first.dynamic != 0) base = Emit(out, ISub, m_u64, New(), {base, first.dynamic});
			if (g.min != first.delta) base = Emit(out, IAdd, m_u64, New(), {base, U64(g.min - first.delta)});
			const auto page1  = CloneLookup(out, first, base);
			const auto offset = Emit(out, BitwiseAnd, m_u64, New(), {base, U64(m_page_size - 1)});
			uint64_t   span   = 0;
			for (const auto& l: g.members) span = std::max(span, l.delta - g.min + (l.dynamic != 0 ? DynamicMax : 0u));
			auto cross = Emit(out, UGreaterThanEqual, m_bool, New(), {offset, U64(m_page_size - span)});
			if (m_opt.measure_common) cross = Emit(out, LogicalNot, m_bool, New(), {True()});
			const auto bad    = Emit(out, LogicalOr, m_bool, New(), {page1.missing, cross});
			const auto host   = Emit(out, Select, m_u64, New(), {bad, first.table, Emit(out, IAdd, m_u64, New(), {page1.entry, offset})});
			const auto there  = Emit(out, LogicalNot, m_bool, New(), {page1.missing});
			const auto note1  = Emit(out, Select, m_u32, New(), {page1.missing, page1.page, U32(0)});
			const auto pointer_type = m_ins[first.pointer][1];
			using Key = std::pair<uint64_t, uint32_t>; // distance, varying distance
			std::map<Key, uint32_t> fast, slow, value;
			const auto add = [&](uint32_t to, const Key& key) {
				if (key.first != 0) to = Emit(out, IAdd, m_u64, New(), {to, U64(key.first)});
				return key.second != 0 ? Emit(out, IAdd, m_u64, New(), {to, key.second}) : to;
			};
			const auto load = [&](uint32_t address) {
				const auto p = Emit(out, ConvertUToPtr, pointer_type, New(), {address});
				return Emit(out, Load, m_u32, New(), {p, 2u, 4u});
			};
			std::unordered_map<uint32_t, uint32_t> made;
			for (auto& l: g.members) {
				if (l.dynamic != 0) l.dynamic = Early(out, l.dynamic, first.pointer, made);
				const Key d {l.delta - g.min, l.dynamic};
				if (!fast.contains(d)) fast[d] = load(add(host, d));
			}
			const auto slow_label = New(), merge = New();
			out.push_back(Make(SelectionMerge, {merge, 0u}));
			out.push_back(Make(BranchConditional, {cross, slow_label, merge}));
			out.push_back(Make(Label, {slow_label}));
			const auto page2  = CloneLookup(out, first, Emit(out, IAdd, m_u64, New(), {base, U64(span)}));
			const auto host1  = Emit(out, Select, m_u64, New(), {page1.missing, first.table, page1.entry});
			const auto host2  = Emit(out, Select, m_u64, New(), {page2.missing, first.table, page2.entry});
			for (const auto& [d, id]: fast) {
				const auto at     = add(offset, d);
				const auto second = Emit(out, UGreaterThanEqual, m_bool, New(), {at, U64(m_page_size)});
				const auto from   = Emit(out, Select, m_u64, New(), {second, host2, host1});
				const auto gone   = Emit(out, Select, m_bool, New(), {second, page2.missing, page1.missing});
				const auto v      = load(Emit(out, IAdd, m_u64, New(), {from, Emit(out, BitwiseAnd, m_u64, New(), {at, U64(m_page_size - 1)})}));
				slow[d]           = Emit(out, Select, m_u32, New(), {gone, U32(0), v});
			}
			const auto note2 = Emit(out, Select, m_u32, New(), {page1.missing, page1.page,
			                        Emit(out, Select, m_u32, New(), {page2.missing, page2.page, U32(0)})});
			out.push_back(Make(Branch, {merge}));
			out.push_back(Make(Label, {merge}));
			for (const auto& [d, id]: fast) value[d] = Emit(out, Phi, m_u32, New(), {id, block, slow[d], slow_label});
			const auto valid = Emit(out, Phi, m_bool, New(), {there, block, True(), slow_label});
			const auto note  = Emit(out, Phi, m_u32, New(), {note1, block, note2, slow_label});
			renamed[first.block] = merge;

			// The members: their result selects the shared value; one store notes the page for all.
			bool always = false;
			for (const auto& l: g.members) {
				auto&    ahead = before[l.result];
				uint32_t ok    = valid;
				for (const auto guard: l.guards) ok = Emit(ahead, LogicalAnd, m_bool, New(), {ok, guard});
				const auto& old = m_ins[l.result];
				replace[l.result] = Make(Select, {m_u32, old[2], ok, value[{l.delta - g.min, l.dynamic}], U32(0)});
				drop.insert(l.pointer);
				drop.insert(l.load);
				drop.insert(l.store);
				always |= l.guards.empty();
			}
			const auto& last  = g.members.back();
			auto&       ahead = before[last.result];
			uint32_t    any   = 0;
			if (!always) {
				for (const auto& l: g.members) {
					uint32_t mine = l.guards.front();
					for (size_t k = 1; k < l.guards.size(); k++) mine = Emit(ahead, LogicalAnd, m_bool, New(), {mine, l.guards[k]});
					any = any == 0 ? mine : Emit(ahead, LogicalOr, m_bool, New(), {any, mine});
				}
			}
			const auto wanted = always ? note : Emit(ahead, Select, m_u32, New(), {any, note, U32(0)});
			const auto variable = m_ins[last.store][1];
			const auto current  = Emit(ahead, Load, m_u32, New(), {variable});
			const auto more     = Emit(ahead, UGreaterThan, m_bool, New(), {current, wanted});
			ahead.push_back(Make(Store, {variable, Emit(ahead, Select, m_u32, New(), {more, current, wanted})}));
		}
		std::vector<uint32_t> words(m_words.begin(), m_words.begin() + 5);
		const auto put = [&](const Ins& s) { words.insert(words.end(), s.begin(), s.end()); };
		for (size_t i = 0; i < m_ins.size(); i++) {
			if (i == m_first_function) for (const auto& s: m_new_constants) put(s);
			if (const auto it = before.find(i); it != before.end()) for (const auto& s: it->second) put(s);
			if (drop.contains(i)) continue;
			auto s = m_ins[i];
			if (const auto it = replace.find(i); it != replace.end()) s = it->second;
			if (Op(s) == Phi) {
				for (size_t w = 4; w < s.size(); w += 2) if (const auto it = renamed.find(s[w]); it != renamed.end()) s[w] = it->second;
			}
			put(s);
		}
		words[3] = m_bound;
		m_words  = std::move(words);
	}

	std::vector<uint32_t>&                  m_words;
	Options                                 m_opt;
	Stats                                   m_stats;
	uint32_t                                m_bound = 0, m_u32 = 0, m_u64 = 0, m_bool = 0, m_true = 0;
	uint64_t                                m_page_size = 0;
	size_t                                  m_first_function = 0;
	std::vector<Ins>                        m_ins;
	std::vector<uint32_t>                   m_block;
	std::unordered_map<uint32_t, size_t>    m_def;
	std::unordered_map<uint32_t, uint64_t>  m_const;
	std::unordered_map<uint64_t, uint32_t>  m_const_u64;
	std::unordered_map<uint32_t, uint32_t>  m_const_u32, m_pointer_class, m_number;
	std::map<std::vector<uint32_t>, uint32_t> m_values;
	std::unordered_map<uint32_t, std::vector<size_t>> m_stores;
	std::unordered_set<uint32_t>            m_loop_header, m_types;
	std::vector<Lookup>                     m_lookups;
	std::vector<Group>                      m_groups;
	std::vector<Ins>                        m_new_constants;
};

inline Stats Run(std::vector<uint32_t>& words, Options options = {}) {
	return Pass(words, options).Run();
}

} // namespace RtShare
