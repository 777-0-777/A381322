#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static std::vector<uint8_t> build_prime_sieve(uint32_t max_val) {
    std::vector<uint8_t> sieve(static_cast<size_t>(max_val) + 1, 1);
    sieve[0] = 0;
    if (max_val >= 1) sieve[1] = 0;
    for (uint32_t i = 2; static_cast<uint64_t>(i) * i <= max_val; ++i) {
        if (sieve[i]) {
            for (uint64_t j = static_cast<uint64_t>(i) * i; j <= max_val; j += i) {
                sieve[static_cast<size_t>(j)] = 0;
            }
        }
    }
    return sieve;
}

static bool verify_clique(const std::vector<uint32_t>& s,
                          int target,
                          const std::vector<uint8_t>& prime_sieve) {
    if (static_cast<int>(s.size()) != target) return false;
    for (int i = 0; i < target; ++i) {
        if (s[static_cast<size_t>(i)] >= prime_sieve.size() || !prime_sieve[s[static_cast<size_t>(i)]]) {
            return false;
        }
        if (i > 0 && s[static_cast<size_t>(i)] <= s[static_cast<size_t>(i - 1)]) return false;
        for (int j = i + 1; j < target; ++j) {
            uint32_t sum = s[static_cast<size_t>(i)] + s[static_cast<size_t>(j)];
            if ((sum & 1U) != 0) return false;
            uint32_t mid = sum >> 1;
            if (mid >= prime_sieve.size() || !prime_sieve[mid]) return false;
        }
    }
    return true;
}

// Fast randomized greedy + plateau local search (simulated-annealing-style clique
// hunting) inside each residue class mod 12 to find a valid K-clique upper bound
// in seconds to minutes instead of exhaustive branching.
static void hunt_upper_bound(uint32_t limit,
                             int target,
                             int c4,
                             int c3,
                             int restarts_per_thread,
                             const std::vector<uint8_t>& prime_sieve,
                             std::atomic<uint32_t>& global_best,
                             std::mutex& io_mtx) {
    std::vector<uint32_t> V;
    if (c4 == 3 && limit >= 3) V.push_back(3);
    for (uint32_t p = 5; p <= limit; p += 2) {
        if (!prime_sieve[p]) continue;
        if ((p & 3U) == static_cast<uint32_t>(c4) && (p % 3U) == static_cast<uint32_t>(c3)) {
            V.push_back(p);
        }
    }
    const int n = static_cast<int>(V.size());
    if (n < target) return;

    const int words = (n + 63) >> 6;
    std::vector<uint64_t> G(static_cast<size_t>(n) * static_cast<size_t>(words), 0);

    #pragma omp parallel for schedule(static, 64)
    for (int i = 1; i < n; ++i) {
        uint32_t vi = V[static_cast<size_t>(i)];
        uint64_t* ri = G.data() + static_cast<size_t>(i) * static_cast<size_t>(words);
        for (int j = 0; j < i; ++j) {
            uint32_t mid = (vi + V[static_cast<size_t>(j)]) >> 1;
            if (prime_sieve[mid]) {
                ri[j >> 6] |= (uint64_t{1} << (j & 63));
            }
        }
    }
    // Symmetrize into full bitset rows for O(1) word operations.
    for (int i = 1; i < n; ++i) {
        const uint64_t* ri = G.data() + static_cast<size_t>(i) * static_cast<size_t>(words);
        for (int j = 0; j < i; ++j) {
            if ((ri[j >> 6] >> (j & 63)) & 1ULL) {
                G[static_cast<size_t>(j) * static_cast<size_t>(words) + static_cast<size_t>(i >> 6)] |=
                    (uint64_t{1} << (i & 63));
            }
        }
    }

    auto row_ptr = [&](int u) -> const uint64_t* {
        return G.data() + static_cast<size_t>(u) * static_cast<size_t>(words);
    };

    #pragma omp parallel
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        uint64_t seed = 0x9E3779B97F4A7C15ULL ^
                        (static_cast<uint64_t>(c4) << 40) ^
                        (static_cast<uint64_t>(c3) << 32) ^
                        (static_cast<uint64_t>(tid + 1) * 0xBF58476D1CE4E5B9ULL);
        std::mt19937_64 rng(seed);

        std::vector<int> clique;
        clique.reserve(static_cast<size_t>(target) + 2);
        std::vector<int> miss_cnt(static_cast<size_t>(n), 0);
        std::vector<int> cand0;
        std::vector<int> cand1;
        cand0.reserve(4096);
        cand1.reserve(4096);

        for (int r = 0; r < restarts_per_thread; ++r) {
            uint32_t cur_cap = global_best.load(std::memory_order_relaxed);
            int max_idx = n;
            if (cur_cap < limit) {
                auto it = std::upper_bound(V.begin(), V.end(), cur_cap);
                max_idx = static_cast<int>(it - V.begin());
                if (max_idx < target) break;
            }

            // Bias starting seed slightly toward upper half where cliques are denser,
            // while still sampling the whole range.
            int start = static_cast<int>(rng() % static_cast<uint64_t>(max_idx));
            if ((r & 1) == 0 && max_idx > 16) {
                int lo = max_idx / 3;
                start = lo + static_cast<int>(rng() % static_cast<uint64_t>(max_idx - lo));
            }

            clique.clear();
            std::fill(miss_cnt.begin(), miss_cnt.begin() + max_idx, 0);

            auto add_v = [&](int v) {
                clique.push_back(v);
                const uint64_t* rv = row_ptr(v);
                for (int u = 0; u < max_idx; ++u) {
                    if (!((rv[u >> 6] >> (u & 63)) & 1ULL)) {
                        ++miss_cnt[static_cast<size_t>(u)];
                    }
                }
                miss_cnt[static_cast<size_t>(v)] += 1000000; // mark inside clique
            };

            auto rem_v = [&](int pos) {
                int v = clique[static_cast<size_t>(pos)];
                clique[static_cast<size_t>(pos)] = clique.back();
                clique.pop_back();
                const uint64_t* rv = row_ptr(v);
                for (int u = 0; u < max_idx; ++u) {
                    if (!((rv[u >> 6] >> (u & 63)) & 1ULL)) {
                        --miss_cnt[static_cast<size_t>(u)];
                    }
                }
                miss_cnt[static_cast<size_t>(v)] -= 1000000;
            };

            add_v(start);

            // Dynamic local search (DLS-MC style): add 0-conflict vertices; when stuck,
            // perform (1,1) plateau swaps using 1-conflict vertices or drop a vertex.
            const int max_steps = 450;
            for (int step = 0; step < max_steps; ++step) {
                if (static_cast<int>(clique.size()) >= target) {
                    std::vector<uint32_t> sol;
                    sol.reserve(static_cast<size_t>(target));
                    for (int idx : clique) sol.push_back(V[static_cast<size_t>(idx)]);
                    std::sort(sol.begin(), sol.end());
                    sol.resize(static_cast<size_t>(target));
                    uint32_t mx = sol.back();
                    if (mx < global_best.load(std::memory_order_relaxed) &&
                        verify_clique(sol, target, prime_sieve)) {
                        std::lock_guard<std::mutex> lk(io_mtx);
                        if (mx < global_best.load(std::memory_order_relaxed)) {
                            global_best.store(mx, std::memory_order_relaxed);
                            std::cout << "FOUND (max = " << mx << ") [class ("
                                      << c4 << " mod 4, " << c3 << " mod 3)]: {";
                            for (size_t i = 0; i < sol.size(); ++i) {
                                if (i > 0) std::cout << ", ";
                                std::cout << sol[i];
                            }
                            std::cout << "}\n" << std::flush;
                        }
                    }
                    break;
                }

                cand0.clear();
                for (int u = 0; u < max_idx; ++u) {
                    if (miss_cnt[static_cast<size_t>(u)] == 0) cand0.push_back(u);
                }
                if (!cand0.empty()) {
                    // Pick among top-degree candidates inside cand0 with randomness.
                    int pick = cand0[static_cast<size_t>(rng() % cand0.size())];
                    if (cand0.size() > 3) {
                        int trials = std::min<int>(8, static_cast<int>(cand0.size()));
                        int best_u = pick;
                        int best_deg = -1;
                        for (int t = 0; t < trials; ++t) {
                            int u = cand0[static_cast<size_t>(rng() % cand0.size())];
                            const uint64_t* ru = row_ptr(u);
                            int d = 0;
                            for (int w : cand0) {
                                if ((ru[w >> 6] >> (w & 63)) & 1ULL) ++d;
                            }
                            if (d > best_deg) {
                                best_deg = d;
                                best_u = u;
                            }
                        }
                        pick = best_u;
                    }
                    add_v(pick);
                    continue;
                }

                // Plateau (1,1) swap: find u missing exactly 1 vertex of current clique.
                cand1.clear();
                for (int u = 0; u < max_idx; ++u) {
                    if (miss_cnt[static_cast<size_t>(u)] == 1) cand1.push_back(u);
                }
                if (!cand1.empty() && clique.size() >= 2) {
                    int u = cand1[static_cast<size_t>(rng() % cand1.size())];
                    const uint64_t* ru = row_ptr(u);
                    int conflict_pos = -1;
                    for (int pos = 0; pos < static_cast<int>(clique.size()); ++pos) {
                        int cv = clique[static_cast<size_t>(pos)];
                        if (!((ru[cv >> 6] >> (cv & 63)) & 1ULL)) {
                            conflict_pos = pos;
                            break;
                        }
                    }
                    if (conflict_pos >= 0) {
                        rem_v(conflict_pos);
                        add_v(u);
                        continue;
                    }
                }

                // Perturb by dropping one random vertex if clique has >= 2 elements.
                if (clique.size() >= 2) {
                    int drop_pos = static_cast<int>(rng() % clique.size());
                    rem_v(drop_pos);
                } else {
                    break;
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    uint32_t limit = (argc >= 2) ? static_cast<uint32_t>(std::stoul(argv[1])) : 3000000U;
    int target = (argc >= 3) ? std::stoi(argv[2]) : 15;
    int restarts = (argc >= 4) ? std::stoi(argv[3]) : 4000;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> prime_sieve = build_prime_sieve(limit);

    std::atomic<uint32_t> global_best(limit + 1);
    std::mutex io_mtx;

    const int classes[4][2] = {{1, 1}, {1, 2}, {3, 1}, {3, 2}};
    for (const auto& cl : classes) {
        hunt_upper_bound(limit, target, cl[0], cl[1], restarts, prime_sieve, global_best, io_mtx);
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    uint32_t best = global_best.load();
    std::cout << std::fixed << std::setprecision(2);
    if (best <= limit) {
        std::cout << "Done in " << elapsed << " s | BEST UPPER BOUND: a(" << target
                  << ") <= " << best << "\n";
    } else {
        std::cout << "Done in " << elapsed << " s | No " << target
                  << "-clique hit within limit=" << limit
                  << " (try larger limit or more restarts)\n";
    }
    return 0;
}
