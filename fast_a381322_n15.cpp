#include <bits/stdc++.h>
using namespace std;

constexpr int MAX_N = 16384;
using B = bitset<MAX_N>;

int main(int argc, char** argv) {
    int L = (argc > 1) ? atoi(argv[1]) : 550000;
    int K = (argc > 2) ? atoi(argv[2]) : 15;
    int only_c4 = (argc > 3) ? atoi(argv[3]) : 0;
    int only_c3 = (argc > 4) ? atoi(argv[4]) : 0;
    int min_max = (argc > 5) ? atoi(argv[5]) : 0;

    auto t0 = chrono::steady_clock::now();

    vector<char> pr(L + 1, 1);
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
            assert(n <= MAX_N);

            vector<B> A(n);
            #pragma omp parallel for schedule(dynamic, 32)
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    if (i != j && E(V[i], V[j])) A[i].set(j);
                }
            }

            #pragma omp parallel for schedule(dynamic, 1)
            for (int v = 0; v < n; ++v) {
                if (V[v] <= min_max) continue;
                if (V[v] > best_max.load(memory_order_relaxed)) continue;

                B P;
                for (int u = 0; u < v; ++u) {
                    if (A[v].test(u)) P.set(u);
                }
                vector<int> cl = {V[v]};

                function<void(B, int)> rec = [&](B cand, int need) {
                    if (V[v] > best_max.load(memory_order_relaxed)) return;
                    if (need == 0) {
                        auto s = cl;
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
                    if ((int)cand.count() < need) return;

                    vector<pair<int, int>> ord;
                    ord.reserve(cand.count());
                    B U = cand;
                    int col = 0;
                    while (U.any()) {
                        ++col;
                        B Q = U;
                        for (int i = Q._Find_first(); i < MAX_N; i = Q._Find_next(i)) {
                            Q.reset(i);
                            Q &= ~A[i];
                            U.reset(i);
                            ord.emplace_back(i, col);
                        }
                    }

                    for (int t = (int)ord.size() - 1; t >= 0; --t) {
                        if (ord[t].second < need) return;
                        int i = ord[t].first;
                        cl.push_back(V[i]);
                        rec(cand & A[i], need - 1);
                        cl.pop_back();
                        cand.reset(i);
                    }
                };

                rec(P, K - 1);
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
