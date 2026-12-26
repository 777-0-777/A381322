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

// Compact local BBMC solver working on a flat 64-bit bitset with zero heap
// allocations inside the recursive search tree.
struct LocalSolverV3 {
    int target_k = 0;
    int need_total = 0;
    int m = 0;
    int words = 0;

    std::vector<uint32_t> primes;
    std::vector<int> global_ids;
    std::vector<uint64_t> adj_flat; // m * words

    // Pre-allocated per-depth scratch buffers (depth in [0 .. target_k])
    std::vector<std::vector<uint64_t>> P_stack;
    std::vector<std::vector<uint64_t>> next_P_stack;
    std::vector<std::vector<int>> order_stack;
    std::vector<std::vector<int>> color_stack;
    std::vector<uint64_t> uncolored;
    std::vector<uint64_t> cand;

    std::vector<int> cur;
    std::vector<std::vector<uint32_t>> found;

    void init_depth_buffers(int max_k) {
        size_t d = static_cast<size_t>(max_k) + 2;
        P_stack.resize(d);
        next_P_stack.resize(d);
        order_stack.resize(d);
        color_stack.resize(d);
        cur.reserve(d);
    }

    inline const uint64_t* adj_row(int u) const {
        return adj_flat.data() + static_cast<size_t>(u) * static_cast<size_t>(words);
    }

    inline int popcount_slice(const uint64_t* p) const {
        int c = 0;
        for (int k = 0; k < words; ++k) c += __builtin_popcountll(p[k]);
        return c;
    }

    void color_sort(const uint64_t* P, int depth) {
        auto& order = order_stack[static_cast<size_t>(depth)];
        auto& colors = color_stack[static_cast<size_t>(depth)];
        order.clear();
        colors.clear();

        uint64_t* unc = uncolored.data();
        uint64_t* cnd = cand.data();
        for (int k = 0; k < words; ++k) unc[k] = P[k];

        int color = 0;
        for (;;) {
            int first_word = -1;
            for (int k = 0; k < words; ++k) {
                if (unc[k] != 0) {
                    first_word = k;
                    break;
                }
            }
            if (first_word < 0) break;

            ++color;
            for (int k = first_word; k < words; ++k) cnd[k] = unc[k];

            for (int wi = first_word; wi < words; ++wi) {
                uint64_t bits = cnd[wi];
                while (bits != 0) {
                    int tz = __builtin_ctzll(bits);
                    int v = (wi << 6) + tz;
                    bits &= bits - 1;

                    order.push_back(v);
                    colors.push_back(color);
                    unc[wi] &= ~(uint64_t{1} << tz);

                    const uint64_t* av = adj_row(v);
                    bits &= ~av[wi];
                    for (int k = wi + 1; k < words; ++k) {
                        cnd[k] &= ~av[k];
                    }
                }
            }
        }
    }

    void expand(int depth, int p_count) {
        int need = need_total - depth;
        if (need == 0) {
            std::vector<uint32_t> sol;
            sol.reserve(static_cast<size_t>(target_k));
            for (int idx : cur) sol.push_back(primes[static_cast<size_t>(idx)]);
            found.push_back(std::move(sol));
            return;
        }
        if (p_count < need) return;

        uint64_t* P = P_stack[static_cast<size_t>(depth)].data();
        color_sort(P, depth);

        // Copy order/colors out of depth slot only by reference (each depth owns its own vector).
        const auto& order = order_stack[static_cast<size_t>(depth)];
        const auto& colors = color_stack[static_cast<size_t>(depth)];
        uint64_t* next_P = P_stack[static_cast<size_t>(depth + 1)].data();

        for (int i = static_cast<int>(order.size()) - 1; i >= 0; --i) {
            if (colors[static_cast<size_t>(i)] < need) return;
            int v = order[static_cast<size_t>(i)];
            P[v >> 6] &= ~(uint64_t{1} << (v & 63));

            const uint64_t* av = adj_row(v);
            int cnt = 0;
            for (int k = 0; k < words; ++k) {
                uint64_t x = P[k] & av[k];
                next_P[k] = x;
                cnt += __builtin_popcountll(x);
            }
            if (cnt >= need - 1) {
                cur.push_back(v);
                expand(depth + 1, cnt);
                cur.pop_back();
            }
        }
    }

    void solve_from_global(int rv_idx,
                           const std::vector<uint32_t>& V,
                           const std::vector<uint64_t>& G_lower,
                           int g_words,
                           int k_target) {
        found.clear();
        target_k = k_target;
        need_total = k_target - 1;
        uint32_t rv = V[static_cast<size_t>(rv_idx)];

        if (need_total == 0) {
            found.push_back({rv});
            return;
        }

        // Gather neighbors u < rv_idx directly from precomputed global lower-triangular bitset.
        global_ids.clear();
        const uint64_t* row_rv = G_lower.data() + static_cast<size_t>(rv_idx) * static_cast<size_t>(g_words);
        int max_w = (rv_idx + 63) >> 6;
        for (int wi = 0; wi < max_w; ++wi) {
            uint64_t bits = row_rv[wi];
            while (bits != 0) {
                int tz = __builtin_ctzll(bits);
                int u = (wi << 6) + tz;
                bits &= bits - 1;
                if (u < rv_idx) global_ids.push_back(u);
            }
        }

        m = static_cast<int>(global_ids.size());
        if (m < need_total) return;

        words = (m + 63) >> 6;
        primes.resize(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) {
            primes[static_cast<size_t>(i)] = V[static_cast<size_t>(global_ids[static_cast<size_t>(i)])];
        }

        // Build compact symmetric adjacency matrix using O(1) bit tests into G_lower
        // (zero prime_sieve lookups, zero edge-support loop, zero O(m^2) degeneracy sort).
        adj_flat.assign(static_cast<size_t>(m) * static_cast<size_t>(words), 0);
        for (int i = 1; i < m; ++i) {
            int gi = global_ids[static_cast<size_t>(i)];
            const uint64_t* row_gi = G_lower.data() + static_cast<size_t>(gi) * static_cast<size_t>(g_words);
            uint64_t* dst_i = adj_flat.data() + static_cast<size_t>(i) * static_cast<size_t>(words);
            for (int j = 0; j < i; ++j) {
                int gj = global_ids[static_cast<size_t>(j)];
                if ((row_gi[gj >> 6] >> (gj & 63)) & 1ULL) {
                    dst_i[j >> 6] |= (uint64_t{1} << (j & 63));
                    adj_flat[static_cast<size_t>(j) * static_cast<size_t>(words) + static_cast<size_t>(i >> 6)] |=
                        (uint64_t{1} << (i & 63));
                }
            }
        }

        // Fast vertex-only (K - 2)-core filter inside N(rv) using single popcounts.
        const int min_deg = k_target - 2;
        if (static_cast<int>(P_stack.size()) < static_cast<size_t>(k_target) + 2) {
            init_depth_buffers(k_target);
        }
        for (int d = 0; d <= k_target + 1; ++d) {
            auto& pv = P_stack[static_cast<size_t>(d)];
            if (static_cast<int>(pv.size()) < words) pv.resize(static_cast<size_t>(words));
            auto& oc = order_stack[static_cast<size_t>(d)];
            if (static_cast<int>(oc.capacity()) < m) oc.reserve(static_cast<size_t>(m));
            auto& cc = color_stack[static_cast<size_t>(d)];
            if (static_cast<int>(cc.capacity()) < m) cc.reserve(static_cast<size_t>(m));
        }
        if (static_cast<int>(uncolored.size()) < words) uncolored.resize(static_cast<size_t>(words));
        if (static_cast<int>(cand.size()) < words) cand.resize(static_cast<size_t>(words));

        uint64_t* P0 = P_stack[0].data();
        for (int k = 0; k < words; ++k) P0[k] = 0;
        int alive_cnt = 0;
        for (int i = 0; i < m; ++i) {
            if (popcount_slice(adj_row(i)) >= min_deg) {
                P0[i >> 6] |= (uint64_t{1} << (i & 63));
                ++alive_cnt;
            }
        }
        if (alive_cnt < need_total) return;

        cur.clear();
        expand(0, alive_cnt);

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
    const int g_words = (n + 63) >> 6;

    // Build global lower-triangular adjacency bitset once in parallel (~60 MB at n=21600).
    std::vector<uint64_t> G_lower(static_cast<size_t>(n) * static_cast<size_t>(g_words), 0);
    #pragma omp parallel for schedule(static, 64)
    for (int i = 1; i < n; ++i) {
        uint32_t vi = V[static_cast<size_t>(i)];
        uint64_t* row = G_lower.data() + static_cast<size_t>(i) * static_cast<size_t>(g_words);
        for (int j = 0; j < i; ++j) {
            uint32_t mid = (vi + V[static_cast<size_t>(j)]) >> 1;
            if (prime_sieve[mid]) {
                row[j >> 6] |= (uint64_t{1} << (j & 63));
            }
        }
    }

    std::atomic<uint32_t> best_max(limit);
    std::mutex io_mtx;
    std::vector<std::vector<uint32_t>> best_sols;

    #pragma omp parallel
    {
        LocalSolverV3 solver;
        solver.init_depth_buffers(target);

        #pragma omp for schedule(dynamic, 1)
        for (int v = 0; v < n; ++v) {
            uint32_t rv = V[static_cast<size_t>(v)];
            if (rv <= min_max) continue;
            if (rv > best_max.load(std::memory_order_relaxed)) continue;

            solver.solve_from_global(v, V, G_lower, g_words, target);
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
