# OEIS A381322 – Exhaustive Clique Search

Exact Tomita / MCQ maximum-clique search for OEIS sequence **A381322**: smallest maximum prime `M` among `n`-element sets of odd primes such that `(p + q) / 2` is prime for every distinct pair `p, q` in the set.

## Verified Results

- **`a(14) = 193937`** (unique optimal 14-element set, `count = 1`):
  `{809, 2837, 8117, 9137, 14057, 19037, 19709, 39929, 60617, 63389, 102797, 152657, 171929, 193937}`
- **`a(15) > 1111111`** (no 15-element set exists with maximum prime `<= 1111111`).

## Method

1. Any pair of odd primes `p, q > 3` with prime midpoint `(p + q) / 2` must share the same residue modulo `4` (`1` or `3`) and modulo `3` (`1` or `2`), while `3` is compatible with both `c3 = 1` and `c3 = 2` when `c4 = 3`. The search partitions all candidates into the 4 independent classes `(c4, c3) in {(1, 1), (1, 2), (3, 1), (3, 2)}`.
2. For each candidate maximum prime `rv <= L` (with `rv > min_max`), `fast_a381322_n15.cpp` builds the compact induced subgraph of all compatible primes `u < rv` in the same class and performs an exhaustive branch-and-bound clique search with greedy graph coloring (`ord_c[t] < need`).
3. Because pruning uses the strict inequality `rv > best_max`, every optimal clique attaining `rv == best_max` is enumerated, proving uniqueness whenever `count == 1`.

## Files

- `fast_a381322_n15.cpp` — C++17 / OpenMP exact clique solver (`LocalSolver`).
- `.github/workflows/run_a381322.yml` — GitHub Actions workflow running the 4 residue classes in parallel and verifying any solution independently in Python.

## Build and Run

```bash
g++ -O3 -march=native -fopenmp fast_a381322_n15.cpp -o fast_a381322_n15
./fast_a381322_n15 <limit> <target> <only_c4> <only_c3> <min_max>
```

Arguments:
- `limit`: upper bound `L` on the maximum prime in the set.
- `target`: clique size `K` (e.g., `14` or `15`).
- `only_c4`: `1` or `3` to restrict `p mod 4`, or `0` for both.
- `only_c3`: `1` or `2` to restrict `p mod 3`, or `0` for both.
- `min_max`: skip root maxima `rv <= min_max` (smaller primes remain eligible as neighbors `u < rv`).

### Quick Verification of `a(14) = 193937`

```bash
./fast_a381322_n15 193937 14 1 2 0
```

Expected output includes:

```text
FOUND (max = 193937): {809, 2837, 8117, 9137, 14057, 19037, 19709, 39929, 60617, 63389, 102797, 152657, 171929, 193937}
Done in ... s | best_max = 193937 | count at best_max = 1
```

Running the other three classes `(1, 1)`, `(3, 1)`, and `(3, 2)` with `limit = 193937` and `target = 14` yields `count at best_max = 0`.
