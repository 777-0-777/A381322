#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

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
        uint32_t pi = s[static_cast<size_t>(i)];
        if (pi >= prime_sieve.size() || !prime_sieve[pi]) return false;
        if (i > 0 && pi <= s[static_cast<size_t>(i - 1)]) return false;
        for (int j = i + 1; j < target; ++j) {
            uint32_t sum = pi + s[static_cast<size_t>(j)];
            if ((sum & 1U) != 0) return false;
            uint32_t mid = sum >> 1;
            if (mid >= prime_sieve.size() || !prime_sieve[mid]) return false;
        }
    }
    return true;
}

static inline int pick_set_bit(const uint64_t* bs, int active_words, int total_bits, uint64_t rnd) {
    int target_bit = static_cast<int>(rnd % static_cast<uint64_t>(total_bits));
    for (int w = 0; w < active_words; ++w) {
        uint64_t x = bs[w];
        if (!x) continue;
        int c = __builtin_popcountll(x);
        if (target_bit < c) {
            while (target_bit > 0) {
                x &= x - 1;
                --target_bit;
            }
            return (w << 6) + __builtin_ctzll(x);
        }
        target_bit -= c;
    }
    return -1;
}

static void hunt_class_bitset(uint32_t limit,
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
        uint64_t rng_state = 0xD1B54A32D192ED03ULL ^
                             (static_cast<uint64_t>(c4) << 40) ^
                             (static_cast<uint64_t>(c3) << 32) ^
                             (static_cast<uint64_t>(tid + 1) * 0x9E3779B97F4A7C15ULL);

        std::vector<uint64_t> C(static_cast<size_t>(words), 0);
        std::vector<uint64_t> nextC(static_cast<size_t>(words), 0);
        std::vector<uint64_t> C_prev(static_cast<size_t>(words), 0);
        std::vector<int> clique;
        clique.reserve(static_cast<size_t>(target) + 2);

        for (int r = 0; r < restarts_per_thread; ++r) {
            uint32_t cur_cap = global_best.load(std::memory_order_relaxed);
            int max_idx = n;
            if (cur_cap <= limit) {
                auto it = std::lower_bound(V.begin(), V.end(), cur_cap);
                max_idx = static_cast<int>(it - V.begin());
                if (max_idx < target) break;
            }
            const int active_words = (max_idx + 63) >> 6;
            const int rem_bits = max_idx & 63;
            const uint64_t tail_mask = (rem_bits == 0) ? ~uint64_t{0} : ((uint64_t{1} << rem_bits) - 1ULL);

            int u0 = static_cast<int>(splitmix64(rng_state) % static_cast<uint64_t>(max_idx));
            const uint64_t* r0 = row_ptr(u0);
            int c_cnt = 0;
            for (int w = 0; w < active_words; ++w) {
                uint64_t x = r0[w];
                if (w == active_words - 1) x &= tail_mask;
                C[static_cast<size_t>(w)] = x;
                c_cnt += __builtin_popcountll(x);
            }
            if (c_cnt < target - 1) continue;

            clique.clear();
            clique.push_back(u0);

            // Fast bitset greedy build: each step intersects C = C & row_ptr(v) over
            // active_words uint64_t words (~845 words at L=3,000,000), trying up to 4
            // random candidates at each depth to maximize surviving |C|.
            bool backtrack_used = false;
            while (static_cast<int>(clique.size()) < target) {
                int need = target - static_cast<int>(clique.size());
                if (c_cnt < need) {
                    if (!backtrack_used && clique.size() >= 3) {
                        backtrack_used = true;
                        clique.pop_back();
                        for (int w = 0; w < active_words; ++w) {
                            C[static_cast<size_t>(w)] = C_prev[static_cast<size_t>(w)];
                        }
                        c_cnt = 0;
                        for (int w = 0; w < active_words; ++w) {
                            c_cnt += __builtin_popcountll(C[static_cast<size_t>(w)]);
                        }
                        if (c_cnt >= target - static_cast<int>(clique.size())) continue;
                    }
                    break;
                }

                if (need == 1) {
                    int last_v = pick_set_bit(C.data(), active_words, c_cnt, splitmix64(rng_state));
                    if (last_v >= 0) clique.push_back(last_v);
                    break;
                }

                int samples = (c_cnt <= 4) ? c_cnt : ((clique.size() <= 4) ? 5 : 3);
                int best_v = -1;
                int best_cnt = -1;

                for (int s = 0; s < samples; ++s) {
                    int cand = pick_set_bit(C.data(), active_words, c_cnt, splitmix64(rng_state));
                    if (cand < 0) continue;
                    const uint64_t* rc = row_ptr(cand);
                    int cnt = 0;
                    for (int w = 0; w < active_words; ++w) {
                        cnt += __builtin_popcountll(C[static_cast<size_t>(w)] & rc[w]);
                    }
                    if (cnt > best_cnt) {
                        best_cnt = cnt;
                        best_v = cand;
                    }
                }

                if (best_v < 0 || best_cnt < need - 1) break;

                for (int w = 0; w < active_words; ++w) {
                    C_prev[static_cast<size_t>(w)] = C[static_cast<size_t>(w)];
                }
                const uint64_t* rb = row_ptr(best_v);
                c_cnt = 0;
                for (int w = 0; w < active_words; ++w) {
                    uint64_t x = C[static_cast<size_t>(w)] & rb[w];
                    nextC[static_cast<size_t>(w)] = x;
                    c_cnt += __builtin_popcountll(x);
                }
                C.swap(nextC);
                clique.push_back(best_v);
            }

            if (static_cast<int>(clique.size()) == target) {
                std::vector<uint32_t> sol;
                sol.reserve(static_cast<size_t>(target));
                for (int idx : clique) sol.push_back(V[static_cast<size_t>(idx)]);
                std::sort(sol.begin(), sol.end());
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
            }
        }
    }
}

int main(int argc, char** argv) {
    uint32_t limit = (argc >= 2) ? static_cast<uint32_t>(std::stoul(argv[1])) : 4000000U;
    int target = (argc >= 3) ? std::stoi(argv[2]) : 15;
    int restarts = (argc >= 4) ? std::stoi(argv[3]) : 500000;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> prime_sieve = build_prime_sieve(limit);

    std::atomic<uint32_t> global_best(limit + 1);
    std::mutex io_mtx;

    const int classes[4][2] = {{1, 1}, {1, 2}, {3, 1}, {3, 2}};
    for (const auto& cl : classes) {
        std::cout << "Hunting class (" << cl[0] << " mod 4, " << cl[1]
                  << " mod 3) with " << restarts << " restarts/thread...\n" << std::flush;
        hunt_class_bitset(limit, target, cl[0], cl[1], restarts, prime_sieve, global_best, io_mtx);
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
                  << "-clique hit within limit=" << limit << "\n";
    }
    return 0;
}
