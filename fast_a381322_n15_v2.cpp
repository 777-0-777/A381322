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

struct Bitset {
    std::vector<uint64_t> w;

    Bitset() = default;
    explicit Bitset(size_t words) : w(words, 0) {}

    inline void set(int i) {
        w[static_cast<size_t>(i) >> 6] |= (uint64_t{1} << (i & 63));
    }
    inline void clear(int i) {
        w[static_cast<size_t>(i) >> 6] &= ~(uint64_t{1} << (i & 63));
    }
    inline bool test(int i) const {
        return (w[static_cast<size_t>(i) >> 6] >> (i & 63)) & 1;
    }
    inline int count() const {
        int c = 0;
        for (uint64_t x : w) c += __builtin_popcountll(x);
        return c;
    }
    inline bool empty() const {
        for (uint64_t x : w) {
            if (x != 0) return false;
        }
        return true;
    }
};

struct LocalSolverV2 {
    int need_total = 0; // K - 1 vertices needed inside N(rv)
    int m = 0;
    int words = 0;
    std::vector<uint32_t> primes; // primes[0..m-1] in degeneracy order
    std::vector<Bitset> adj;      // full symmetric adjacency inside core
    std::vector<int> cur;
    std::vector<std::vector<uint32_t>> found;

    void color_sort(const Bitset& P, std::vector<int>& order, std::vector<int>& colors) const {
        order.clear();
        colors.clear();
        Bitset uncolored = P;
        Bitset cand(static_cast<size_t>(words));
        int color = 0;
        while (!uncolored.empty()) {
            ++color;
            cand = uncolored;
            for (int wi = 0; wi < words; ++wi) {
                uint64_t bits = cand.w[static_cast<size_t>(wi)];
                while (bits != 0) {
                    int tz = __builtin_ctzll(bits);
                    int v = (wi << 6) + tz;
                    bits &= bits - 1;
                    order.push_back(v);
                    colors.push_back(color);
                    uncolored.clear(v);
                    const auto& av = adj[static_cast<size_t>(v)].w;
                    bits &= ~av[static_cast<size_t>(wi)];
                    for (int k = wi + 1; k < words; ++k) {
                        cand.w[static_cast<size_t>(k)] &= ~av[static_cast<size_t>(k)];
                    }
                }
            }
        }
    }

    void expand(const Bitset& P, int depth) {
        int need = need_total - depth;
        if (need == 0) {
            std::vector<uint32_t> sol;
            sol.reserve(static_cast<size_t>(need_total + 1));
            for (int idx : cur) sol.push_back(primes[static_cast<size_t>(idx)]);
            found.push_back(std::move(sol));
            return;
        }
        if (P.count() < need) return;

        std::vector<int> order;
        std::vector<int> colors;
        order.reserve(static_cast<size_t>(m));
        colors.reserve(static_cast<size_t>(m));
        color_sort(P, order, colors);

        Bitset P_mut = P;
        Bitset next_P(static_cast<size_t>(words));

        for (int i = static_cast<int>(order.size()) - 1; i >= 0; --i) {
            if (colors[static_cast<size_t>(i)] < need) return;
            int v = order[static_cast<size_t>(i)];
            P_mut.clear(v);

            const auto& av = adj[static_cast<size_t>(v)].w;
            int cnt = 0;
            for (int k = 0; k < words; ++k) {
                uint64_t x = P_mut.w[static_cast<size_t>(k)] & av[static_cast<size_t>(k)];
                next_P.w[static_cast<size_t>(k)] = x;
                cnt += __builtin_popcountll(x);
            }
            if (cnt >= need - 1) {
                cur.push_back(v);
                expand(next_P, depth + 1);
                cur.pop_back();
            }
        }
    }

    void solve(uint32_t rv,
               const std::vector<uint32_t>& nbr_primes,
               const std::vector<uint8_t>& prime_sieve,
               int target_k) {
        found.clear();
        need_total = target_k - 1;
        if (need_total == 0) {
            found.push_back({rv});
            return;
        }
        int n0 = static_cast<int>(nbr_primes.size());
        if (n0 < need_total) return;

        int w0 = (n0 + 63) >> 6;
        std::vector<Bitset> raw_adj(static_cast<size_t>(n0), Bitset(static_cast<size_t>(w0)));
        std::vector<int> deg(static_cast<size_t>(n0), 0);

        for (int i = 0; i < n0; ++i) {
            uint32_t pi = nbr_primes[static_cast<size_t>(i)];
            for (int j = i + 1; j < n0; ++j) {
                uint32_t mid = (pi + nbr_primes[static_cast<size_t>(j)]) >> 1;
                if (prime_sieve[mid]) {
                    raw_adj[static_cast<size_t>(i)].set(j);
                    raw_adj[static_cast<size_t>(j)].set(i);
                    ++deg[static_cast<size_t>(i)];
                    ++deg[static_cast<size_t>(j)];
                }
            }
        }

        const int min_deg = target_k - 2; // degree required inside N(rv)
        const int min_sup = target_k - 3; // common neighbors required per edge inside N(rv)

        Bitset alive(static_cast<size_t>(w0));
        for (int i = 0; i < n0; ++i) {
            if (deg[static_cast<size_t>(i)] >= min_deg) {
                alive.set(i);
            }
        }
        if (alive.count() < need_total) return;

        // Iteratively apply (K-2)-core vertex pruning and (K-3)-edge-support pruning.
        bool changed = true;
        while (changed) {
            changed = false;
            for (int i = 0; i < n0; ++i) {
                if (!alive.test(i)) continue;
                int d = 0;
                for (int k = 0; k < w0; ++k) {
                    uint64_t x = raw_adj[static_cast<size_t>(i)].w[static_cast<size_t>(k)] &
                                 alive.w[static_cast<size_t>(k)];
                    raw_adj[static_cast<size_t>(i)].w[static_cast<size_t>(k)] = x;
                    d += __builtin_popcountll(x);
                }
                deg[static_cast<size_t>(i)] = d;
                if (d < min_deg) {
                    alive.clear(i);
                    changed = true;
                }
            }
            if (alive.count() < need_total) return;

            if (min_sup > 0) {
                for (int i = 0; i < n0; ++i) {
                    if (!alive.test(i)) continue;
                    for (int wi = i >> 6; wi < w0; ++wi) {
                        uint64_t bits = raw_adj[static_cast<size_t>(i)].w[static_cast<size_t>(wi)];
                        while (bits != 0) {
                            int tz = __builtin_ctzll(bits);
                            int j = (wi << 6) + tz;
                            bits &= bits - 1;
                            if (j <= i) continue;
                            int common = 0;
                            for (int k = 0; k < w0; ++k) {
                                common += __builtin_popcountll(
                                    raw_adj[static_cast<size_t>(i)].w[static_cast<size_t>(k)] &
                                    raw_adj[static_cast<size_t>(j)].w[static_cast<size_t>(k)] &
                                    alive.w[static_cast<size_t>(k)]);
                            }
                            if (common < min_sup) {
                                raw_adj[static_cast<size_t>(i)].clear(j);
                                raw_adj[static_cast<size_t>(j)].clear(i);
                                --deg[static_cast<size_t>(i)];
                                --deg[static_cast<size_t>(j)];
                                changed = true;
                            }
                        }
                    }
                    if (deg[static_cast<size_t>(i)] < min_deg) {
                        alive.clear(i);
                        changed = true;
                    }
                }
                if (alive.count() < need_total) return;
            }
        }

        // Collect surviving vertices and order them by degeneracy (smallest degree first).
        std::vector<int> surv;
        for (int i = 0; i < n0; ++i) {
            if (alive.test(i)) surv.push_back(i);
        }
        m = static_cast<int>(surv.size());
        if (m < need_total) return;

        std::vector<uint8_t> removed(static_cast<size_t>(n0), 0);
        std::vector<int> cur_deg = deg;
        std::vector<int> old_order;
        old_order.reserve(static_cast<size_t>(m));
        for (int step = 0; step < m; ++step) {
            int best_v = -1;
            int best_d = 1 << 30;
            for (int v : surv) {
                if (!removed[static_cast<size_t>(v)] && cur_deg[static_cast<size_t>(v)] < best_d) {
                    best_d = cur_deg[static_cast<size_t>(v)];
                    best_v = v;
                }
            }
            removed[static_cast<size_t>(best_v)] = 1;
            old_order.push_back(best_v);
            for (int u : surv) {
                if (!removed[static_cast<size_t>(u)] && raw_adj[static_cast<size_t>(best_v)].test(u)) {
                    --cur_deg[static_cast<size_t>(u)];
                }
            }
        }

        words = (m + 63) >> 6;
        primes.resize(static_cast<size_t>(m));
        adj.assign(static_cast<size_t>(m), Bitset(static_cast<size_t>(words)));
        for (int i = 0; i < m; ++i) {
            primes[static_cast<size_t>(i)] = nbr_primes[static_cast<size_t>(old_order[static_cast<size_t>(i)])];
        }
        for (int i = 0; i < m; ++i) {
            int oi = old_order[static_cast<size_t>(i)];
            for (int j = i + 1; j < m; ++j) {
                int oj = old_order[static_cast<size_t>(j)];
                if (raw_adj[static_cast<size_t>(oi)].test(oj)) {
                    adj[static_cast<size_t>(i)].set(j);
                    adj[static_cast<size_t>(j)].set(i);
                }
            }
        }

        Bitset all(static_cast<size_t>(words));
        for (int i = 0; i < m; ++i) all.set(i);
        cur.clear();
        expand(all, 0);

        for (auto& sol : found) {
            sol.push_back(rv);
            std::sort(sol.begin(), sol.end());
        }
    }
};

static void run_class(uint32_t limit,
                      int target,
                      int c4,
                      int c3,
                      uint32_t min_max,
                      const std::vector<uint8_t>& prime_sieve) {
    auto t0 = std::chrono::steady_clock::now();

    std::vector<uint32_t> V;
    if (c4 == 3 && limit >= 3) {
        V.push_back(3);
    }
    for (uint32_t p = 5; p <= limit; p += 2) {
        if (!prime_sieve[p]) continue;
        if ((p & 3U) == static_cast<uint32_t>(c4) && (p % 3U) == static_cast<uint32_t>(c3)) {
            V.push_back(p);
        }
    }

    const int n = static_cast<int>(V.size());
    std::atomic<uint32_t> best_max(limit);
    std::mutex io_mtx;
    std::vector<std::vector<uint32_t>> best_sols;

    #pragma omp parallel
    {
        LocalSolverV2 solver;
        std::vector<uint32_t> nbrs;
        nbrs.reserve(2048);

        #pragma omp for schedule(dynamic, 1)
        for (int v = 0; v < n; ++v) {
            uint32_t rv = V[static_cast<size_t>(v)];
            if (rv <= min_max) continue;
            if (rv > best_max.load(std::memory_order_relaxed)) continue;

            nbrs.clear();
            for (int u = 0; u < v; ++u) {
                uint32_t mid = (V[static_cast<size_t>(u)] + rv) >> 1;
                if (prime_sieve[mid]) {
                    nbrs.push_back(V[static_cast<size_t>(u)]);
                }
            }
            if (static_cast<int>(nbrs.size()) < target - 1) continue;

            solver.solve(rv, nbrs, prime_sieve, target);
            if (!solver.found.empty()) {
                std::lock_guard<std::mutex> lk(io_mtx);
                uint32_t cur_best = best_max.load(std::memory_order_relaxed);
                if (rv <= cur_best) {
                    if (rv < cur_best) {
                        best_max.store(rv, std::memory_order_relaxed);
                        best_sols.clear();
                    }
                    for (const auto& s : solver.found) {
                        best_sols.push_back(s);
                        std::cout << "FOUND (max = " << rv << "): {";
                        for (size_t i = 0; i < s.size(); ++i) {
                            if (i > 0) std::cout << ", ";
                            std::cout << s[i];
                        }
                        std::cout << "}\n" << std::flush;
                    }
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    uint32_t final_best = best_max.load();

    std::sort(best_sols.begin(), best_sols.end());
    best_sols.erase(std::unique(best_sols.begin(), best_sols.end()), best_sols.end());

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "class (" << c4 << " mod 4, " << c3 << " mod 3): "
              << n << " vertices | best_max=" << final_best
              << " | elapsed " << elapsed << " s\n\n";
    std::cout << "Optimal solutions (max == " << final_best << "):\n";
    for (const auto& s : best_sols) {
        std::cout << "{";
        for (size_t i = 0; i < s.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << s[i];
        }
        std::cout << "}\n";
    }
    std::cout << "Done in " << elapsed << " s | best_max = " << final_best
              << " | count at best_max = " << best_sols.size() << "\n"
              << std::flush;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <limit> <target> [only_c4=0] [only_c3=0] [min_max=0]\n";
        return 1;
    }
    uint32_t limit = static_cast<uint32_t>(std::stoul(argv[1]));
    int target = std::stoi(argv[2]);
    int only_c4 = (argc >= 4) ? std::stoi(argv[3]) : 0;
    int only_c3 = (argc >= 5) ? std::stoi(argv[4]) : 0;
    uint32_t min_max = (argc >= 6) ? static_cast<uint32_t>(std::stoul(argv[5])) : 0;

    std::vector<uint8_t> prime_sieve = build_prime_sieve(limit);

    const int classes[4][2] = {{1, 1}, {1, 2}, {3, 1}, {3, 2}};
    for (const auto& cl : classes) {
        if (only_c4 != 0 && cl[0] != only_c4) continue;
        if (only_c3 != 0 && cl[1] != only_c3) continue;
        run_class(limit, target, cl[0], cl[1], min_max, prime_sieve);
    }
    return 0;
}
