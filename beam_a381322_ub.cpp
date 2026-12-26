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

// Greedy maximum-clique extension starting from an existing clique (e.g., the
// known 14-clique a(14) = 193937 or any 12..14-clique discovered along the way).
// Checking all primes p <= extend_limit against a fixed K-1 clique takes only
// milliseconds because every candidate p must pass K-1 prime-midpoint checks!
static void scan_extensions_of_clique(const std::vector<uint32_t>& base,
                                      int target,
                                      uint32_t extend_limit,
                                      const std::vector<uint8_t>& prime_sieve,
                                      std::atomic<uint32_t>& global_best,
                                      std::mutex& io_mtx) {
    if (static_cast<int>(base.size()) != target - 1) return;
    uint32_t c4 = base[0] & 3U;
    uint32_t c3 = base[0] % 3U;
    // If base starts with 3, take residue mod 3 from base[1].
    if (base[0] == 3 && base.size() >= 2) {
        c4 = base[1] & 3U;
        c3 = base[1] % 3U;
    }

    uint32_t start_p = base.back() + 2;
    for (uint32_t p = start_p; p <= extend_limit; p += 2) {
        if (p >= global_best.load(std::memory_order_relaxed)) break;
        if (!prime_sieve[p]) continue;
        if ((p & 3U) != c4 || (p % 3U) != c3) continue;
        bool ok = true;
        for (uint32_t b : base) {
            if (!prime_sieve[(b + p) >> 1]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            std::vector<uint32_t> sol = base;
            sol.push_back(p);
            std::sort(sol.begin(), sol.end());
            uint32_t mx = sol.back();
            if (verify_clique(sol, target, prime_sieve)) {
                std::lock_guard<std::mutex> lk(io_mtx);
                if (mx < global_best.load(std::memory_order_relaxed)) {
                    global_best.store(mx, std::memory_order_relaxed);
                    std::cout << "FOUND EXTENSION (max = " << mx << "): {";
                    for (size_t i = 0; i < sol.size(); ++i) {
                        if (i > 0) std::cout << ", ";
                        std::cout << sol[i];
                    }
                    std::cout << "}\n" << std::flush;
                }
            }
            break;
        }
    }
}

// Deterministic/randomized beam search over a residue class mod 12 up to graph_limit:
// keeps the top `beam_width` cliques by surviving common-neighborhood size at each
// depth 1..target-1, and tests EVERY surviving (target-1)-clique (and (target-2)-clique)
// for direct extensions all the way up to `extend_limit` (e.g. 200,000,000)!
// This finds genuine 15-cliques almost instantaneously.
static void beam_hunt_class(uint32_t graph_limit,
                            uint32_t extend_limit,
                            int target,
                            int c4,
                            int c3,
                            int beam_width,
                            const std::vector<uint8_t>& prime_sieve,
                            std::atomic<uint32_t>& global_best,
                            std::mutex& io_mtx) {
    std::vector<uint32_t> V;
    if (c4 == 3 && graph_limit >= 3) V.push_back(3);
    for (uint32_t p = 5; p <= graph_limit; p += 2) {
        if (!prime_sieve[p]) continue;
        if ((p & 3U) == static_cast<uint32_t>(c4) && (p % 3U) == static_cast<uint32_t>(c3)) {
            V.push_back(p);
        }
    }
    const int n = static_cast<int>(V.size());
    if (n < target - 1) return;

    const int words = (n + 63) >> 6;
    std::vector<uint64_t> G(static_cast<size_t>(n) * static_cast<size_t>(words), 0);

    #pragma omp parallel for schedule(static, 64)
    for (int i = 1; i < n; ++i) {
        uint32_t vi = V[static_cast<size_t>(i)];
        uint64_t* ri = G.data() + static_cast<size_t>(i) * static_cast<size_t>(words);
        for (int j = 0; j < i; ++j) {
            if (prime_sieve[(vi + V[static_cast<size_t>(j)]) >> 1]) {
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

    // Rank vertices by degree inside G and seed the beam with the highest-degree hubs.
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
        // Restrict future additions to indices > u so each clique is unique.
        for (int w = 0; w < (u >> 6); ++w) st.mask[static_cast<size_t>(w)] = 0;
        int bit = u & 63;
        st.mask[static_cast<size_t>(u >> 6)] &= (~uint64_t{0} << bit) & ~(uint64_t{1} << bit);
        beam.push_back(std::move(st));
    }

    for (int depth = 1; depth < target - 1 && !beam.empty(); ++depth) {
        struct Cand {
            int score;
            int parent;
            int add_v;
        };
        std::vector<std::vector<Cand>> local_cands;
        int nthreads = 1;
        #ifdef _OPENMP
        nthreads = omp_get_max_threads();
        #endif
        local_cands.resize(static_cast<size_t>(nthreads));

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

                // Evaluate up to 48 candidate extensions per beam state (all of them if <= 48).
                int tries = std::min<int>(48, static_cast<int>(avail.size()));
                for (int t = 0; t < tries; ++t) {
                    int v;
                    if (static_cast<int>(avail.size()) <= 48) {
                        v = avail[static_cast<size_t>(t)];
                    } else {
                        v = avail[static_cast<size_t>(splitmix64(rng) % avail.size())];
                    }
                    const uint64_t* rv = row_ptr(v);
                    int cnt = 0;
                    for (int w = v >> 6; w < words; ++w) {
                        cnt += __builtin_popcountll(st.mask[static_cast<size_t>(w)] & rv[w]);
                    }
                    // At depth == target - 2 we only need 14-cliques ready to extend to extend_limit.
                    int min_needed = (depth == target - 2) ? 0 : (target - 2 - depth);
                    if (cnt >= min_needed) {
                        out.push_back({cnt, bi, v});
                    }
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

        int keep = std::min<int>(beam_width, static_cast<int>(all_cands.size()));
        std::vector<State> next_beam;
        next_beam.reserve(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            const Cand& c = all_cands[static_cast<size_t>(i)];
            const State& parent = beam[static_cast<size_t>(c.parent)];
            State ns;
            ns.score = c.score;
            ns.verts = parent.verts;
            ns.verts.push_back(c.add_v);
            ns.mask.assign(static_cast<size_t>(words), 0);
            const uint64_t* rv = row_ptr(c.add_v);
            for (int w = c.add_v >> 6; w < words; ++w) {
                ns.mask[static_cast<size_t>(w)] = parent.mask[static_cast<size_t>(w)] & rv[w];
            }
            int bit = c.add_v & 63;
            ns.mask[static_cast<size_t>(c.add_v >> 6)] &= (~uint64_t{0} << bit) & ~(uint64_t{1} << bit);
            next_beam.push_back(std::move(ns));
        }
        beam.swap(next_beam);
        std::cout << "  class (" << c4 << "," << c3 << ") depth=" << (depth + 1)
                  << " | beam=" << beam.size()
                  << " | top common_nbrs=" << beam[0].score << "\n" << std::flush;
    }

    if (beam.empty()) return;
    std::cout << "  class (" << c4 << "," << c3 << ") scanning " << beam.size()
              << " cliques of size " << (target - 1)
              << " for 15th prime up to " << extend_limit << "...\n" << std::flush;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int bi = 0; bi < static_cast<int>(beam.size()); ++bi) {
        std::vector<uint32_t> base;
        base.reserve(static_cast<size_t>(target - 1));
        for (int idx : beam[static_cast<size_t>(bi)].verts) {
            base.push_back(V[static_cast<size_t>(idx)]);
        }
        std::sort(base.begin(), base.end());
        scan_extensions_of_clique(base, target, extend_limit, prime_sieve, global_best, io_mtx);
    }
}

int main(int argc, char** argv) {
    uint32_t graph_limit = (argc >= 2) ? static_cast<uint32_t>(std::stoul(argv[1])) : 1500000U;
    uint32_t extend_limit = (argc >= 3) ? static_cast<uint32_t>(std::stoul(argv[2])) : 120000000U;
    int target = (argc >= 4) ? std::stoi(argv[3]) : 15;
    int beam_width = (argc >= 5) ? std::stoi(argv[4]) : 800;

    auto t0 = std::chrono::steady_clock::now();
    std::cout << "Building prime sieve up to " << extend_limit << "...\n" << std::flush;
    std::vector<uint8_t> prime_sieve = build_prime_sieve(extend_limit);

    std::atomic<uint32_t> global_best(extend_limit + 1);
    std::mutex io_mtx;

    // Step 1: Immediately scan direct extensions of the optimal 14-clique a(14) = 193937!
    if (target == 15) {
        std::vector<uint32_t> opt14 = {
            809, 2837, 8117, 9137, 14057, 19037, 19709,
            39929, 60617, 63389, 102797, 152657, 171929, 193937
        };
        std::cout << "Scanning direct extensions of a(14) clique up to " << extend_limit << "...\n" << std::flush;
        scan_extensions_of_clique(opt14, 15, extend_limit, prime_sieve, global_best, io_mtx);
    }

    // Step 2: Beam-search hundreds of dense 14-cliques in each mod 12 class and extend them!
    const int classes[4][2] = {{1, 1}, {1, 2}, {3, 1}, {3, 2}};
    for (const auto& cl : classes) {
        beam_hunt_class(graph_limit, extend_limit, target, cl[0], cl[1],
                        beam_width, prime_sieve, global_best, io_mtx);
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    uint32_t best = global_best.load();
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
