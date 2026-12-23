#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace std;
using u64 = uint64_t;

static constexpr int MAX_WORDS = 64; // до 4096 сусідів в однієї вершини V[v] (хватає далеко за L = 10^7)
static constexpr int MAX_DEG = MAX_WORDS * 64;

struct LocalSolver {
    int deg;
    int words;
    int root_prime;
    const vector<int>& nbrs;
    const vector<u64>& adj; // deg * words слів, рядок i = сусіди i в межах [0, deg)
    atomic<int>& best_max;
    set<vector<int>>& found;
    int cl[64];
    int cl_sz = 0;

    void rec(const u64* cand, int cand_cnt, int need) {
        if (root_prime > best_max.load(memory_order_relaxed)) return;
        if (need == 0) {
            vector<int> s(cl, cl + cl_sz);
            sort(s.begin(), s.end());
            int cur_max = s.back();

            int prev = best_max.load(memory_order_relaxed);
            while (cur_max < prev &&
                   !best_max.compare_exchange_weak(prev, cur_max, memory_order_relaxed)) {}

            #pragma omp critical
            {
                if (found.insert(s).second) {
                    printf("\nFOUND (max = %d): {", cur_max);
                    for (size_t i = 0; i < s.size(); ++i) {
                        printf("%s%d", i ? ", " : "", s[i]);
                    }
                    printf("}\n");
                    fflush(stdout);
                }
            }
            return;
        }
        if (cand_cnt < need) return;

        u64 U[MAX_WORDS];
        u64 Q[MAX_WORDS];
        int ord_v[MAX_DEG];
        int ord_c[MAX_DEG];
        int ord_n = 0;

        for (int w = 0; w < words; ++w) U[w] = cand[w];

        int col = 0;
        while (true) {
            bool any = false;
            for (int w = 0; w < words; ++w) {
                Q[w] = U[w];
                if (Q[w]) any = true;
            }
            if (!any) break;
            ++col;

            for (int w = 0; w < words; ++w) {
                while (Q[w]) {
                    int b = __builtin_ctzll(Q[w]);
                    int i = (w << 6) + b;
                    u64 bit = u64{1} << b;
                    U[w] ^= bit;
                    Q[w] ^= bit;
                    ord_v[ord_n] = i;
                    ord_c[ord_n] = col;
                    ++ord_n;

                    const u64* row = adj.data() + (size_t)i * words;
                    for (int k = w; k < words; ++k) {
                        Q[k] &= ~row[k];
                    }
                }
            }
        }

        u64 rem[MAX_WORDS];
        u64 next_cand[MAX_WORDS];
        for (int w = 0; w < words; ++w) rem[w] = cand[w];
        int rem_cnt = cand_cnt;

        for (int t = ord_n - 1; t >= 0; --t) {
            if (ord_c[t] < need) return;
            int i = ord_v[t];
            const u64* row = adj.data() + (size_t)i * words;

            int nc = 0;
            for (int w = 0; w < words; ++w) {
                u64 x = rem[w] & row[w];
                next_cand[w] = x;
                nc += __builtin_popcountll(x);
            }

            cl[cl_sz++] = nbrs[i];
            rec(next_cand, nc, need - 1);
            --cl_sz;

            rem[i >> 6] &= ~(u64{1} << (i & 63));
            --rem_cnt;
            if (rem_cnt < need) return;
        }
    }
};

int main(int argc, char** argv) {
    int L = (argc > 1) ? atoi(argv[1]) : 550000;
    int K = (argc > 2) ? atoi(argv[2]) : 15;
    int only_c4 = (argc > 3) ? atoi(argv[3]) : 0;
    int only_c3 = (argc > 4) ? atoi(argv[4]) : 0;
    int min_max = (argc > 5) ? atoi(argv[5]) : 0;

    auto t0 = chrono::steady_clock::now();

    vector<uint8_t> pr(L + 1, 1);
    pr[0] = pr[1] = 0;
    for (long i = 2; i * i <= L; ++i) {
        if (pr[i]) {
            for (long j = i * i; j <= L; j += i) pr[j] = 0;
        }
    }

    auto E = [&](int p, int q) {
        int s = p + q;
        return (s & 1) == 0 && pr[s >> 1];
    };

    atomic<int> best_max(L);
    set<vector<int>> found;

    for (int c4 : {1, 3}) {
        if (only_c4 && c4 != only_c4) continue;
        for (int c3 : {1, 2}) {
            if (only_c3 && c3 != only_c3) continue;

            vector<int> V;
            for (int p = 3; p <= L; ++p) {
                if (pr[p] && p % 4 == c4 && (p % 3 == c3 || p == 3)) {
                    V.push_back(p);
                }
            }
            int n = (int)V.size();

            #pragma omp parallel for schedule(dynamic, 1)
            for (int v = 0; v < n; ++v) {
                int rv = V[v];
                if (rv <= min_max) continue;
                if (rv > best_max.load(memory_order_relaxed)) continue;

                vector<int> nbrs;
                for (int u = 0; u < v; ++u) {
                    if (E(rv, V[u])) nbrs.push_back(V[u]);
                }
                int deg = (int)nbrs.size();
                if (deg < K - 1 || deg > MAX_DEG) continue;

                int words = (deg + 63) >> 6;
                vector<u64> adj((size_t)deg * words, 0);
                for (int i = 0; i < deg; ++i) {
                    int pi = nbrs[i];
                    u64* row_i = adj.data() + (size_t)i * words;
                    for (int j = i + 1; j < deg; ++j) {
                        if (E(pi, nbrs[j])) {
                            row_i[j >> 6] |= (u64{1} << (j & 63));
                            adj[(size_t)j * words + (i >> 6)] |= (u64{1} << (i & 63));
                        }
                    }
                }

                u64 init_cand[MAX_WORDS];
                for (int w = 0; w < words; ++w) init_cand[w] = ~u64{0};
                if (deg & 63) {
                    init_cand[words - 1] = (u64{1} << (deg & 63)) - 1;
                }

                LocalSolver solver{deg, words, rv, nbrs, adj, best_max, found};
                solver.cl[solver.cl_sz++] = rv;
                solver.rec(init_cand, deg, K - 1);
            }

            double el = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
            printf("class (%d mod 4, %d mod 3): %d vertices | best_max=%d | elapsed %.2f s\n",
                   c4, c3, n, best_max.load(), el);
            fflush(stdout);
        }
    }

    int bm = best_max.load();
    int at_best = 0;
    printf("\nOptimal solutions (max == %d):\n", bm);
    for (const auto& s : found) {
        if (s.back() == bm) {
            ++at_best;
            printf("{");
            for (size_t i = 0; i < s.size(); ++i) {
                printf("%s%d", i ? ", " : "", s[i]);
            }
            printf("}\n");
        }
    }

    double total = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    printf("Done in %.2f s | best_max = %d | count at best_max = %d\n", total, bm, at_best);
    return 0;
}
