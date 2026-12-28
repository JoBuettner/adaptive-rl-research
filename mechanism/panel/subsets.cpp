// Optional CPU accelerator for the fixed-experiment audit. Each input word
// packs two output bits, then a bit for each possible sensor/dial reading.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

#ifdef __BMI2__
#include <immintrin.h>
#endif

using Word = std::uint32_t;
using Counts = std::array<int, 4>;

static Word compact(Word row, Word selected) {
#ifdef __BMI2__
    return _pext_u32(row, selected);
#else
    Word result = 0;
    for (Word bit = 1; selected; bit <<= 1) {
        if (row & (selected & -selected)) result |= bit;
        selected &= selected - 1;
    }
    return result;
#endif
}

struct Search {
    int queries, deadline;
    int travel[16], endings[16];
    std::vector<Word> rows;
    int best = 0, last = -1;
    Word chosen = 0;
    std::uint64_t visited = 0;

    static int guess(const Counts &c, int exclude = -1) {
        int wins = 0;
        for (int j = 0; j < 4; ++j)
            if (j != exclude) wins = std::max(wins, c[j]);
        return wins;
    }

    // Before the last reading all four answers are feasible. With only two
    // actions left, the answer opposite the current dials becomes infeasible.
    static int constrained(const Counts *groups, int size, int split, int exclude) {
        int wins = 0;
        for (int i = 0; i < size; ++i) {
            if (i & split) continue;
            const auto &a = groups[i], &b = groups[i | split];
            Counts both;
            for (int j = 0; j < 4; ++j) both[j] = a[j] + b[j];
            wins += std::max(guess(both), guess(a, exclude) + guess(b, exclude));
        }
        return wins;
    }

    void evaluate(Word subset, int points, int count, int cost) {
        const int size = 1 << count;
        Counts groups[1 << 10];
        std::fill_n(groups, size, Counts{});
        const Word selected = (subset << 2) | 3;
        for (Word row : rows) {
            const Word code = compact(row, selected);
            ++groups[code >> 2][code & 3];
        }
        int upper = 0;
        for (int i = 0; i < size; ++i) upper += guess(groups[i]);
        if (upper <= best) return;
        if (cost <= deadline - 3) {
            best = upper;
            chosen = subset;
            last = -1;
            return;
        }
        int split = 1;
        for (int q = 0; q < queries && best < upper; ++q) {
            if (!(subset & (1u << q))) continue;
            if (endings[points] & (1 << (q % 4))) {
                int value = constrained(groups, size, split, (q % 4) ^ 3);
                if (value > best) {
                    best = value;
                    chosen = subset;
                    last = q;
                }
            }
            split <<= 1;
        }
    }

    void visit(Word subset, int points, int count, int start) {
        int cost = count + travel[points];
        if (cost > deadline - 2) return;
        ++visited;
        evaluate(subset, points, count, cost);
        if (cost == deadline - 2) return;
        for (int q = start; q < queries; ++q)
            visit(subset | (1u << q), points | (1 << (q % 4)), count + 1, q + 1);
    }
};

int main() {
    Search s;
    int n;
    if (!(std::cin >> s.queries >> s.deadline >> n) ||
        s.queries < 4 || s.queries > 28 || s.queries % 4 ||
        s.deadline < 3 || s.deadline > 12 || n < 1 || n > 10000) return 1;
    for (int j = 0; j < 16; ++j)
        if (!(std::cin >> s.travel[j] >> s.endings[j]) || s.travel[j] < 0) return 1;
    s.rows.resize(n);
    for (Word &row : s.rows) if (!(std::cin >> row)) return 1;
    s.visit(0, 0, 0, 0);
    std::cout << s.best << " " << s.chosen << " " << s.last << " " << s.visited << "\n";
}
