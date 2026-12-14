// Re-run greedy top-ten vocabulary coverage with a target-blind budget prefix.
// Rank information is consumed only after the selector picks a row.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

extern "C" int replay_coverage(int n_pools, int vocab_size, const int* pool,
                               const int* pool_sizes, const int* words,
                               const int* saved_coverage, const uint8_t* target_hits,
                               uint8_t* result) {
    constexpr int width = 250, cuts = 10, n_budgets = 25;
    std::vector<int> first(vocab_size, -1), seen(vocab_size, -1);
    std::array<int, width*10> next, token;
    for (int p = 0; p < n_pools; ++p) {
        const int* ids = pool + p*width;
        int n = pool_sizes[p];
        for (int j = 0; j < n*10; ++j) {
            int w = words[10*ids[j/10] + j%10];
            token[j] = w;
            next[j] = first[w];
            first[w] = j;
        }
        int previous = 0;
        for (int b = 0; b < n_budgets; ++b) {
            int allowed = std::min(10*(b+1), n);
            uint8_t* out = result + (p*n_budgets+b)*cuts;
            if (allowed == previous) {
                std::copy_n(out-cuts, cuts, out);
                continue;
            }
            previous = allowed;
            std::array<int, width> gain;
            gain.fill(10);
            int stamp = p*n_budgets + b;
            uint8_t found = 0;
            int limit = std::min(100, allowed);
            for (int j = 0; j < limit; ++j) {
                int pick = j < 7 ? j : int(std::max_element(gain.begin(), gain.begin()+allowed) - gain.begin());
                gain[pick] = -1000;
                int id = ids[pick];
                if (allowed == n && saved_coverage[p*100+j] != id) return p+1;
                found |= target_hits[id];
                if ((j+1)%10 == 0) out[j/10] = found;
                for (int k = 0; k < 10; ++k) {
                    int w = token[pick*10+k];
                    if (seen[w] == stamp) continue;
                    seen[w] = stamp;
                    for (int edge=first[w]; edge != -1; edge=next[edge])
                        --gain[edge/10];
                }
            }
            // Short pools and budgets need fewer rows than some list caps.
            for (int col = limit/10; col < cuts; ++col) out[col] = found;
        }
        for (int j=0; j<n*10; ++j) first[token[j]]=-1;
    }
    return 0;
}
