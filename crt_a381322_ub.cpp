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

static inline bool in_opt14_sumfree_crt(uint32_t p) {
    if ((p & 3U) != 1U) return false;
    if ((p % 3U) != 2U) return false;
    uint32_t r5 = p % 5U;
    if (r5 != 2U && r5 != 4U) return false;
    uint32_t r7 = p % 7U;
    if (r7 != 1U && r7 != 2U && r7 != 4U) return false;
    uint32_t r11 = p % 11U;
    if (!((0x5C4U >> r11) & 1U)) return false; // {2, 6, 7, 8, 10}
    uint32_t r13 = p % 13U;
    if (!((0x87AU >> r13) & 1U)) return false; // {1, 3, 4, 5, 6, 11}
    uint32_t r17 = p % 17U;
    if (!((0xF542U >> r17) & 1U)) return false; // {1, 6, 8, 10, 12, 13, 14, 15}
    uint32_t r19 = p % 19U;
    if (!((0x70CF0U >> r19) & 1U)) return false; // {4, 5, 6, 7, 10, 11, 16, 17, 18}
    return true;
}

struct CrtSolver {
    int target;
    int words;
    const std::vector<uint32_t>& V;
    const std::vector<uint64_t>& G;
    const std::vector<uint8_t>& sieve;
    std::atomic<uint32_t>& best_max;
    std::mutex& io_mtx;
    std::vector<int> cur;
    std::vector<std::vector<int>> order_buf;
    std::vector<std::vector<int>> color_buf;
    std::vector<std::vector<uint64_t>> p_buf;
    std::vector<uint64_t> uncol;
    std::vector<uint64_t> cand;

    CrtSolver(int target_,
              int words_,
              const std::vector<uint32_t>& V_,
              const std::vector<uint64_t>& G_,
              const std::vector<uint8_t>& sieve_,
              std::atomic<uint32_t>& best_max_,
              std::mutex& io_mtx_)
        : target(target_),
          words(words_),
          V(V_),
          G(G_),
          sieve(sieve_),
          best_max(best_max_),
          io_mtx(io_mtx_),
          order_buf(static_cast<size_t>(target_ + 1)),
          color_buf(static_cast<size_t>(target_ + 1)),
          p_buf(static_cast<size_t>(target_ + 1), std::vector<uint64_t>(static_cast<size_t>(words_), 0)),
          uncol(static_cast<size_t>(words_), 0),
          cand(static_cast<size_t>(words_), 0) {}

    inline const uint64_t* row(int v) const {
        return G.data() + static_cast<size_t>(v) * static_cast<size_t>(words);
    }

    void color_sort(const std::vector<uint64_t>& P,
                    int active_words,
                    std::vector<int>& order,
                    std::vector<int>& colors) {
        order.clear();
        colors.clear();
        int any = 0;
        for (int w = 0; w < active_words; ++w) {
            uncol[static_cast<size_t>(w)] = P[static_cast<size_t>(w)];
            any |= (P[static_cast<size_t>(w)] != 0);
        }
        int col = 0;
        while (any) {
            ++col;
            for (int w = 0; w < active_words; ++w) {
                cand[static_cast<size_t>(w)] = uncol[static_cast<size_t>(w)];
            }
            any = 0;
            for (int w = 0; w < active_words; ++w) {
                uint64_t bits = cand[static_cast<size_t>(w)];
                while (bits != 0) {
                    int tz = __builtin_ctzll(bits);
                    int v = (w << 6) + tz;
                    bits &= bits - 1;
                    order.push_back(v);
                    colors.push_back(col);
                    uncol[static_cast<size_t>(w)] &= ~(uint64_t{1} << tz);
                    const uint64_t* rv = row(v);
                    bits &= ~rv[w];
                    for (int k = w + 1; k < active_words; ++k) {
                        cand[static_cast<size_t>(k)] &= ~rv[k];
                    }
                }
                if (uncol[static_cast<size_t>(w)] != 0) any = 1;
            }
        }
    }

    void dfs(int depth, int active_words, uint32_t root_val) {
        if (root_val >= best_max.load(std::memory_order_relaxed)) return;
        int need = target - depth;
        if (need == 0) {
            std::vector<uint32_t> sol;
            sol.reserve(static_cast<size_t>(target));
            for (int idx : cur) sol.push_back(V[static_cast<size_t>(idx)]);
            std::sort(sol.begin(), sol.end());
            uint32_t mx = sol.back();
            if (mx < best_max.load(std::memory_order_relaxed) &&
                verify_clique(sol, target, sieve)) {
                std::lock_guard<std::mutex> lk(io_mtx);
                if (mx < best_max.load(std::memory_order_relaxed)) {
                    best_max.store(mx, std::memory_order_relaxed);
                    std::cout << "FOUND (max = " << mx << "): {";
                    for (size_t i = 0; i < sol.size(); ++i) {
                        if (i > 0) std::cout << ", ";
                        std::cout << sol[i];
                    }
                    std::cout << "}\n" << std::flush;
                }
            }
            return;
        }

        auto& P = p_buf[static_cast<size_t>(depth)];
        int cnt = 0;
        for (int w = 0; w < active_words; ++w) {
            cnt += __builtin_popcountll(P[static_cast<size_t>(w)]);
        }
        if (cnt < need) return;

        auto& order = order_buf[static_cast<size_t>(depth)];
        auto& colors = color_buf[static_cast<size_t>(depth)];
        color_sort(P, active_words, order, colors);

        auto& nextP = p_buf[static_cast<size_t>(depth + 1)];
        for (int i = static_cast<int>(order.size()) - 1; i >= 0; --i) {
            if (colors[static_cast<size_t>(i)] < need) return;
            int v = order[static_cast<size_t>(i)];
            P[static_cast<size_t>(v >> 6)] &= ~(uint64_t{1} << (v & 63));
            const uint64_t* rv = row(v);
            int ncnt = 0;
            for (int w = 0; w < active_words; ++w) {
                uint64_t x = P[static_cast<size_t>(w)] & rv[w];
                nextP[static_cast<size_t>(w)] = x;
                ncnt += __builtin_popcountll(x);
            }
            if (ncnt >= need - 1) {
                cur.push_back(v);
                dfs(depth + 1, active_words, root_val);
                cur.pop_back();
                if (root_val >= best_max.load(std::memory_order_relaxed)) return;
            }
        }
    }
};

int main(int argc, char** argv) {
    uint32_t limit = (argc >= 2) ? static_cast<uint32_t>(std::stoul(argv[1])) : 30000000U;
    int target = (argc >= 3) ? std::stoi(argv[2]) : 15;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> sieve = build_prime_sieve(limit);

    std::vector<uint32_t> V;
    for (uint32_t p = 5; p <= limit; p += 2) {
        if (sieve[p] && in_opt14_sumfree_crt(p)) {
            V.push_back(p);
        }
    }
    const int n = static_cast<int>(V.size());
    const int words = (n + 63) >> 6;
    std::cout << "CRT sum-free subset (q <= 19) up to " << limit
              << ": n = " << n << " vertices (words = " << words << ")\n" << std::flush;

    std::vector<uint64_t> G(static_cast<size_t>(n) * static_cast<size_t>(words), 0);
    #pragma omp parallel for schedule(static, 32)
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

    std::atomic<uint32_t> best_max(limit + 1);
    std::mutex io_mtx;

    #pragma omp parallel
    {
        CrtSolver solver(target, words, V, G, sieve, best_max, io_mtx);
        #pragma omp for schedule(dynamic, 1)
        for (int r = target - 1; r < n; ++r) {
            uint32_t rv = V[static_cast<size_t>(r)];
            if (rv >= best_max.load(std::memory_order_relaxed)) continue;
            int active_words = (r + 63) >> 6;
            const uint64_t* rr = solver.row(r);
            int cnt = 0;
            for (int w = 0; w < active_words; ++w) {
                uint64_t x = rr[w];
                if (w == active_words - 1 && (r & 63) != 0) {
                    x &= (uint64_t{1} << (r & 63)) - 1ULL;
                }
                solver.p_buf[1][static_cast<size_t>(w)] = x;
                cnt += __builtin_popcountll(x);
            }
            if (cnt < target - 1) continue;
            solver.cur.clear();
            solver.cur.push_back(r);
            solver.dfs(1, active_words, rv);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    uint32_t best = best_max.load();
    std::cout << std::fixed << std::setprecision(2);
    if (best <= limit) {
        std::cout << "Done in " << elapsed << " s | BEST CRT UPPER BOUND: a("
                  << target << ") <= " << best << "\n";
    } else {
        std::cout << "Done in " << elapsed << " s | No " << target
                  << "-clique in this fixed CRT subset <= " << limit << "\n";
    }
    return 0;
}
