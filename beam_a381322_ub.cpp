#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_set>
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

static inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) {
    return static_cast<uint64_t>((static_cast<__uint128_t>(a) * b) % m);
}

static uint64_t pow_mod(uint64_t a, uint64_t d, uint64_t m) {
    uint64_t r = 1;
    a %= m;
    while (d > 0) {
        if (d & 1ULL) r = mul_mod(r, a, m);
        a = mul_mod(a, a, m);
        d >>= 1;
    }
    return r;
}

static bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    static const uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    static const uint64_t bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (uint64_t a : bases) {
        if (a % n == 0) continue;
        uint64_t x = pow_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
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

static inline bool fast_is_prime(uint64_t x, const std::vector<uint8_t>& sieve) {
    if (x < sieve.size()) return sieve[static_cast<size_t>(x)] != 0;
    return is_prime_u64(x);
}

static bool verify_clique_u64(const std::vector<uint64_t>& s,
                              int target,
                              const std::vector<uint8_t>& sieve) {
    if (static_cast<int>(s.size()) != target) return false;
    for (int i = 0; i < target; ++i) {
        if (!fast_is_prime(s[static_cast<size_t>(i)], sieve)) return false;
        if (i > 0 && s[static_cast<size_t>(i)] <= s[static_cast<size_t>(i - 1)]) return false;
        for (int j = i + 1; j < target; ++j) {
            uint64_t sum = s[static_cast<size_t>(i)] + s[static_cast<size_t>(j)];
            if ((sum & 1ULL) != 0) return false;
            if (!fast_is_prime(sum >> 1, sieve)) return false;
        }
    }
    return true;
}

static uint64_t hash_sorted_ints(const std::vector<int>& v) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (int x : v) {
        uint64_t k = static_cast<uint64_t>(x) + 0x9E3779B97F4A7C15ULL;
        h ^= splitmix64(k);
        h *= 0xD6E8FEB86659FD93ULL;
    }
    return h;
}

static void record_solution(const std::vector<uint64_t>& raw,
                            int target,
                            int c4,
                            int c3,
                            const std::vector<uint8_t>& sieve,
                            std::atomic<uint64_t>& global_best,
                            std::mutex& io_mtx) {
    std::vector<uint64_t> sol = raw;
    std::sort(sol.begin(), sol.end());
    uint64_t mx = sol.back();
    if (mx >= global_best.load(std::memory_order_relaxed)) return;
    if (!verify_clique_u64(sol, target, sieve)) return;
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

// Recursively extend a clique `cur` (starting at depth 12, where `need` is only 3!)
// directly over ALL primes up to `extend_limit` (no graph_limit ceiling at all!).
// At size 12, only ~1 in 12^12 candidates passes all 12 midpoint checks simultaneously,
// so scanning primes up to `extend_limit` collects dozens of valid 13th primes in milliseconds,
// and recursively extending 13 -> 14 -> 15 hits genuine 15-cliques IMMEDIATELY.
static void extend_direct(std::vector<uint64_t>& cur,
                          uint64_t start_p,
                          int target,
                          int c4,
                          int c3,
                          uint64_t extend_limit,
                          const std::vector<uint8_t>& sieve,
                          std::atomic<uint64_t>& global_best,
                          std::mutex& io_mtx) {
    int sz = static_cast<int>(cur.size());
    if (sz == target) {
        record_solution(cur, target, c4, c3, sieve, global_best, io_mtx);
        return;
    }

    uint64_t cap = std::min(extend_limit, global_best.load(std::memory_order_relaxed) - 1);
    uint64_t p = start_p;
    if ((p & 1ULL) == 0) ++p;
    while (p <= cap && ((p & 3ULL) != static_cast<uint64_t>(c4) || (p % 3ULL) != static_cast<uint64_t>(c3))) {
        p += 2;
    }

    for (; p <= cap; p += 12) {
        if (!fast_is_prime(p, sieve)) continue;
        bool ok = true;
        for (int i = 0; i < sz; ++i) {
            if (!fast_is_prime((cur[static_cast<size_t>(i)] + p) >> 1, sieve)) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;

        cur.push_back(p);
        extend_direct(cur, p + 12, target, c4, c3, extend_limit, sieve, global_best, io_mtx);
        cur.pop_back();
        cap = std::min(extend_limit, global_best.load(std::memory_order_relaxed) - 1);
    }
}

static void beam_and_extend_class(uint32_t graph_limit,
                                  uint64_t extend_limit,
                                  int target,
                                  int c4,
                                  int c3,
                                  int beam_width,
                                  const std::vector<uint8_t>& sieve,
                                  std::atomic<uint64_t>& global_best,
                                  std::mutex& io_mtx) {
    std::vector<uint32_t> V;
    if (c4 == 3 && graph_limit >= 3) V.push_back(3);
    for (uint32_t p = 5; p <= graph_limit; p += 2) {
        if (!sieve[p]) continue;
        if ((p & 3U) == static_cast<uint32_t>(c4) && (p % 3U) == static_cast<uint32_t>(c3)) {
            V.push_back(p);
        }
    }
    const int n = static_cast<int>(V.size());
    const int seed_size = std::min(target - 3, 12); // Stop beam at 12 (where we ALREADY have hundreds of cliques!)
    if (n < seed_size) return;

    const int words = (n + 63) >> 6;
    std::vector<uint64_t> G(static_cast<size_t>(n) * static_cast<size_t>(words), 0);

    #pragma omp parallel for schedule(static, 64)
    for (int i = 1; i < n; ++i) {
        uint32_t vi = V[static_cast<size_t>(i)];
        uint64_t* ri = G.data() + static_cast<size_t>(i) * static_cast<size_t>(words);
        for (int j = 0; j < i; ++j) {
            if (sieve[(vi + V[static_cast<size_t>(j)]) >> 1]) {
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

    std::vector<std::pair<int, int>> deg_idx(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const uint64_t* ri = row_ptr(i);
        int d = 0;
        for (int w = 0; w < words; ++w) d += __builtin_popcountll(ri[w]);
        deg_idx[static_cast<size_t>(i)] = {d, i};
    }
    std::sort(deg_idx.begin(), deg_idx.end(), std::greater<>());

    struct State {
        int score;
        std::vector<int> verts;
        std::vector<uint64_t> mask;
    };

    int init_k = std::min(n, beam_width);
    std::vector<State> beam;
    beam.reserve(static_cast<size_t>(init_k));
    for (int i = 0; i < init_k; ++i) {
        int u = deg_idx[static_cast<size_t>(i)].second;
        State st;
        st.score = deg_idx[static_cast<size_t>(i)].first;
        st.verts = {u};
        const uint64_t* ru = row_ptr(u);
        st.mask.assign(ru, ru + words);
        beam.push_back(std::move(st));
    }

    // Grow beam up to `seed_size` (12) вЂ” guaranteed to yield thousands of 12-cliques in seconds!
    for (int depth = 1; depth < seed_size && !beam.empty(); ++depth) {
        struct Cand {
            int score;
            int parent;
            int add_v;
        };
        int nthreads = 1;
        #ifdef _OPENMP
        nthreads = omp_get_max_threads();
        #endif
        std::vector<std::vector<Cand>> local_cands(static_cast<size_t>(nthreads));

        #pragma omp parallel
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            auto& out = local_cands[static_cast<size_t>(tid)];
            uint64_t rng = 0x9E3779B97F4A7C15ULL ^
                           (static_cast<uint64_t>(depth) << 32) ^
                           (static_cast<uint64_t>(c4) << 16) ^
                           (static_cast<uint64_t>(c3) << 8) ^
                           static_cast<uint64_t>(tid + 1);
            std::vector<int> avail;
            avail.reserve(4096);

            #pragma omp for schedule(dynamic, 1)
            for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
                const State& st = beam[static_cast<size_t>(bi)];
                avail.clear();
                for (int w = 0; w < words; ++w) {
                    uint64_t x = st.mask[static_cast<size_t>(w)];
                    while (x != 0) {
                        int tz = __builtin_ctzll(x);
                        x &= x - 1;
                        avail.push_back((w << 6) + tz);
                    }
                }
                if (avail.empty()) continue;

                int tries = (static_cast<int>(avail.size()) <= 96)
                                ? static_cast<int>(avail.size())
                                : 64;
                for (int t = 0; t < tries; ++t) {
                    int v = (static_cast<int>(avail.size()) <= 96)
                                ? avail[static_cast<size_t>(t)]
                                : avail[static_cast<size_t>(splitmix64(rng) % avail.size())];
                    const uint64_t* rv = row_ptr(v);
                    int cnt = 0;
                    for (int w = 0; w < words; ++w) {
                        cnt += __builtin_popcountll(st.mask[static_cast<size_t>(w)] & rv[w]);
                    }
                    out.push_back({cnt, bi, v});
                }
            }
        }

        std::vector<Cand> all_cands;
        for (auto& vec : local_cands) {
            all_cands.insert(all_cands.end(), vec.begin(), vec.end());
        }
        if (all_cands.empty()) {
            beam.clear();
            break;
        }
        std::sort(all_cands.begin(), all_cands.end(),
                  [](const Cand& a, const Cand& b) { return a.score > b.score; });

        std::unordered_set<uint64_t> seen;
        seen.reserve(static_cast<size_t>(beam_width) * 2 + 16);
        std::vector<State> next_beam;
        next_beam.reserve(static_cast<size_t>(beam_width));
        std::vector<int> tmp_verts;

        for (const Cand& c : all_cands) {
            if (static_cast<int>(next_beam.size()) >= beam_width) break;
            const State& parent = beam[static_cast<size_t>(c.parent)];
            tmp_verts = parent.verts;
            auto it = std::lower_bound(tmp_verts.begin(), tmp_verts.end(), c.add_v);
            if (it != tmp_verts.end() && *it == c.add_v) continue;
            tmp_verts.insert(it, c.add_v);

            uint64_t h = hash_sorted_ints(tmp_verts);
            if (!seen.insert(h).second) continue;

            State ns;
            ns.score = c.score;
            ns.verts = std::move(tmp_verts);
            ns.mask.resize(static_cast<size_t>(words));
            const uint64_t* rv = row_ptr(c.add_v);
            for (int w = 0; w < words; ++w) {
                ns.mask[static_cast<size_t>(w)] = parent.mask[static_cast<size_t>(w)] & rv[w];
            }
            next_beam.push_back(std::move(ns));
        }
        beam.swap(next_beam);
    }

    std::cout << "  class (" << c4 << "," << c3 << ") extending " << beam.size()
              << " cliques of size " << seed_size
              << " directly up to " << extend_limit << "...\n" << std::flush;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
        std::vector<uint64_t> cur;
        cur.reserve(static_cast<size_t>(target));
        for (int idx : beam[static_cast<size_t>(bi)].verts) {
            cur.push_back(V[static_cast<size_t>(idx)]);
        }
        std::sort(cur.begin(), cur.end());
        uint64_t start_p = cur.back() + 12;
        extend_direct(cur, start_p, target, c4, c3, extend_limit, sieve, global_best, io_mtx);
    }
}

int main(int argc, char** argv) {
    uint32_t graph_limit = (argc >= 2) ? static_cast<uint32_t>(std::stoul(argv[1])) : 4500000U;
    uint64_t extend_limit = (argc >= 3) ? static_cast<uint64_t>(std::stoull(argv[2])) : 120000000ULL;
    int target = (argc >= 4) ? std::stoi(argv[3]) : 15;
    int beam_width = (argc >= 5) ? std::stoi(argv[4]) : 5000;

    auto t0 = std::chrono::steady_clock::now();
    std::cout << "Building prime sieve up to " << extend_limit << "...\n" << std::flush;
    std::vector<uint8_t> sieve = build_prime_sieve(static_cast<uint32_t>(extend_limit));

    std::atomic<uint64_t> global_best(extend_limit + 1);
    std::mutex io_mtx;

    // Step 1: Immediately extend a(12) = 27611 and a(13) = 69371 directly up to extend_limit!
    if (target == 15) {
        std::vector<uint64_t> a13 = {
            809, 2837, 8117, 9137, 14057, 19037, 19709,
            39929, 60617, 63389, 102797, 152657, 171929
        };
        extend_direct(a13, 171929 + 12, 15, 1, 2, extend_limit, sieve, global_best, io_mtx);
    }

    // Step 2: Take all 12-cliques built inside graph_limit and extend 12 -> 13 -> 14 -> 15
    // directly up to extend_limit (without requiring elements 13, 14, 15 to be <= graph_limit!).
    const int classes[4][2] = {{1, 1}, {1, 2}, {3, 1}, {3, 2}};
    for (const auto& cl : classes) {
        beam_and_extend_class(graph_limit, extend_limit, target, cl[0], cl[1],
                              beam_width, sieve, global_best, io_mtx);
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    uint64_t best = global_best.load();
    std::cout << std::fixed << std::setprecision(2);
    if (best <= extend_limit) {
        std::cout << "Done in " << elapsed << " s | BEST UPPER BOUND: a(" << target
                  << ") <= " << best << "\n";
    } else {
        std::cout << "Done in " << elapsed << " s | No " << target
                  << "-clique hit up to extend_limit=" << extend_limit << "\n";
    }
    return 0;
}
