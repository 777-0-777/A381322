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

static uint64_t hash_sorted_ints(const std::vector<int>& v) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (int x : v) {
        uint64_t k = static_cast<uint64_t>(x) + 0x9E3779B97F4A7C15ULL;
        h ^= splitmix64(k);
        h *= 0xD6E8FEB86659FD93ULL;
    }
    return h;
}

static void scan_extensions_of_clique(const std::vector<uint32_t>& base,
                                      int target,
                                      uint32_t extend_limit,
                                      const std::vector<uint8_t>& prime_sieve,
                                      std::atomic<uint32_t>& global_best,
                                      std::mutex& io_mtx) {
    if (static_cast<int>(base.size()) != target - 1) return;
    uint32_t c4 = base[0] & 3U;
    uint32_t c3 = base[0] % 3U;
    if (base[0] == 3 && base.size() >= 2) {
        c4 = base[1] & 3U;
        c3 = base[1] % 3U;
    }

    uint32_t cap = std::min(extend_limit, global_best.load(std::memory_order_relaxed) - 1);
    for (uint32_t p = 5; p <= cap; p += 2) {
        if ((p & 3U) != c4 || (p % 3U) != c3) continue;
        if (!prime_sieve[p]) continue;
        bool dup = false;
        bool ok = true;
        for (uint32_t b : base) {
            if (b == p) {
                dup = true;
                break;
            }
            if (!prime_sieve[(b + p) >> 1]) {
                ok = false;
                break;
            }
        }
        if (dup || !ok) continue;

        std::vector<uint32_t> sol = base;
        sol.push_back(p);
        std::sort(sol.begin(), sol.end());
        uint32_t mx = sol.back();
        if (verify_clique(sol, target, prime_sieve)) {
            std::lock_guard<std::mutex> lk(io_mtx);
            if (mx < global_best.load(std::memory_order_relaxed)) {
                global_best.store(mx, std::memory_order_relaxed);
                cap = std::min(extend_limit, mx - 1);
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
        std::vector<int> verts; // always kept sorted
        std::vector<uint64_t> mask; // FULL common neighborhood (all indices 0..n-1)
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

    for (int depth = 1; depth < target - 1 && !beam.empty(); ++depth) {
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

                int tries = std::min<int>(64, static_cast<int>(avail.size()));
                int min_needed = (depth == target - 2) ? 0 : (target - 2 - depth);
                for (int t = 0; t < tries; ++t) {
                    int v;
                    if (static_cast<int>(avail.size()) <= 64) {
                        v = avail[static_cast<size_t>(t)];
                    } else {
                        v = avail[static_cast<size_t>(splitmix64(rng) % avail.size())];
                    }
                    const uint64_t* rv = row_ptr(v);
                    int cnt = 0;
                    for (int w = 0; w < words; ++w) {
                        cnt += __builtin_popcountll(st.mask[static_cast<size_t>(w)] & rv[w]);
                    }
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
        std::cout << "  class (" << c4 << "," << c3 << ") depth=" << (depth + 1)
                  << " | beam=" << beam.size()
                  << " | top common_nbrs=" << (beam.empty() ? 0 : beam[0].score)
                  << "\n" << std::flush;

        // If any clique at depth == target - 1 already has common_nbrs >= 1 inside G,
        // we IMMEDIATELY have a verified 15-clique <= graph_limit!
        if (depth + 1 == target - 1) {
            for (const State& st : beam) {
                if (st.score <= 0) break;
                for (int w = 0; w < words; ++w) {
                    uint64_t x = st.mask[static_cast<size_t>(w)];
                    while (x != 0) {
                        int tz = __builtin_ctzll(x);
                        x &= x - 1;
                        int extra = (w << 6) + tz;
                        std::vector<uint32_t> sol;
                        sol.reserve(static_cast<size_t>(target));
                        for (int idx : st.verts) sol.push_back(V[static_cast<size_t>(idx)]);
                        sol.push_back(V[static_cast<size_t>(extra)]);
                        std::sort(sol.begin(), sol.end());
                        uint32_t mx = sol.back();
                        if (mx < global_best.load(std::memory_order_relaxed) &&
                            verify_clique(sol, target, prime_sieve)) {
                            std::lock_guard<std::mutex> lk(io_mtx);
                            if (mx < global_best.load(std::memory_order_relaxed)) {
                                global_best.store(mx, std::memory_order_relaxed);
                                std::cout << "FOUND IN-GRAPH (max = " << mx << ") [class ("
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
