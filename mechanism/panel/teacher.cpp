// Fast version of continuation.planner for the six-label, 15-action study.
// Each input group contains all compatible public-prior rows after reading
// the five sensors at 00. The same decision must serve the whole current group.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <unordered_map>

using Set = __uint128_t;
struct Hash {
    size_t operator()(Set b) const {
        return uint64_t(b) ^ (uint64_t(b >> 64) * 0x9e3779b97f4a7c15ULL);
    }
};
static int count(Set b) {
    return __builtin_popcountll(b) + __builtin_popcountll(b >> 64);
}
constexpr int Q = 20, H = 10;
using Values = std::array<std::array<int, H+1>,4>;
struct Solver {
    std::array<Set, Q> queries{};
    std::array<Set, 4> answers{};
    std::unordered_map<Set, Values, Hash> cache;
    const Values& solve(Set b) {
        auto [entry, fresh] = cache.try_emplace(b);
        auto &v = entry->second;
        if (!fresh) return v;
        bool certain = false;
        for (int p=0; p<4; ++p) {
            std::fill(v[p].begin()+1, v[p].end(), count(b & answers[p]));
            certain |= (b & answers[p]) == b;
        }
        if (!certain) for (int q=0; q<Q; ++q) {
            Set yes = b & queries[q];
            if (!yes || yes==b) continue;
            const auto &a = solve(yes)[q%4], &d = solve(b ^ yes)[q%4];
            for (int h=2; h<=H; ++h)
                v[q%4][h] = std::max(v[q%4][h], a[h-1]+d[h-1]);
        }
        for (int bit : {1,2}) for (int h=H; h>=2; --h)
            for (int p=0; p<4; ++p)
                v[p][h] = std::max(v[p][h],v[p^bit][h-1]);
        return v;
    }
    // Emit one trace per hypothesis in input order. Prefer delivery on ties.
    void emit(Set b, Set row, int xy, int left) {
        int wins = solve(b)[xy][left];
        for (int p=0; p<4; ++p) {
            if (__builtin_popcount(p^xy)<left && count(b & answers[p])==wins) {
                std::cout << Q+p << '\n';
                return;
            }
        }
        for (int q=0; q<Q; ++q) {
            int p=q%4, h=left-1-__builtin_popcount(p^xy);
            Set yes = b & queries[q];
            if (!yes || yes==b || h<=0) continue;
            if (solve(yes)[p][h]+solve(b^yes)[p][h]==wins) {
                std::cout << q << ' ';
                emit(yes & row ? yes : b^yes, row, p, h);
                return;
            }
        }
        throw std::logic_error("unreachable continuation value");
    }
};
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n;
    while (std::cin >> n) {
        if (n<1 || n>127) return 1;
        Solver s;
        for (int i=0; i<n; ++i) {
            unsigned word;
            if (!(std::cin >> word)) return 1;
            s.answers[word & 3] |= Set(1)<<i;
            for (int q=0; q<Q; ++q)
                if (word & (1u<<(2+q))) s.queries[q] |= Set(1)<<i;
        }
        for (int i=0; i<n; ++i) s.emit((Set(1)<<n)-1, Set(1)<<i, 0, H);
    }
}
