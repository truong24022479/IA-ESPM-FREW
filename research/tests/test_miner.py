"""Correctness tests: the vectorized miner must agree with a brute-force definition.

Run:  python -m pytest research/tests/test_miner.py
"""

import itertools
import unittest

import numpy as np

from iaesp.miner import contains_bruteforce, match, mine


def random_db(seed, n=120, W=4, m=5, p=0.35):
    rng = np.random.default_rng(seed)
    X = rng.random((n, W, m)) < p
    y = (rng.random(n) < 0.4).astype(int)
    g = rng.integers(0, 2, n)
    return X, y, g


def all_patterns(m, max_items, W):
    """Every sequence of non-empty sorted itemsets with <= max_items items in total."""
    itemsets = [c for k in range(1, max_items + 1) for c in itertools.combinations(range(m), k)]
    out = []

    def rec(prefix, used):
        if prefix:
            out.append(tuple(prefix))
        if len(prefix) == W:
            return
        for s in itemsets:
            if used + len(s) <= max_items:
                rec(prefix + [s], used + len(s))

    rec([], 0)
    return out


class MinerTest(unittest.TestCase):
    def test_supports_match_bruteforce(self):
        for seed, gap in [(0, 1), (1, 2), (2, 3)]:
            X, y, g = random_db(seed)
            seqs = [[set(np.flatnonzero(X[s, p])) for p in range(X.shape[1])] for s in range(len(X))]
            res = mine(
                X,
                y,
                g,
                ["A", "B"],
                [f"i{j}" for j in range(5)],
                min_sup=0.15,
                min_count=3,
                max_items=3,
                max_gap=gap,
                verbose=False,
            )
            mined = dict(zip(res.patterns, res.counts, strict=True))
            n_pos = np.array([((g == k) & (y == 1)).sum() for k in range(2)] + [(y == 1).sum()])
            need = np.maximum(0.15 * n_pos, 3)
            for pat in all_patterns(5, 3, X.shape[1]):
                hit = np.array([contains_bruteforce(s, pat, gap) for s in seqs])
                pos = np.array([(hit & (g == k) & (y == 1)).sum() for k in range(2)] + [(hit & (y == 1)).sum()])
                frequent = (pos >= need).any()
                self.assertEqual(frequent, pat in mined, f"completeness/soundness failed for {pat}")
                if frequent:
                    neg_all = (hit & (y == 0)).sum()
                    self.assertEqual(mined[pat][-1], pos[-1])
                    self.assertEqual(mined[pat][-2], neg_all)

    def test_match_equals_bruteforce(self):
        X, y, g = random_db(7, n=60)
        seqs = [[set(np.flatnonzero(X[s, p])) for p in range(X.shape[1])] for s in range(len(X))]
        pats = all_patterns(5, 3, X.shape[1])[:400]
        M = match(pats, X, max_gap=2)
        for k, pat in enumerate(pats):
            ref = [contains_bruteforce(s, pat, 2) for s in seqs]
            self.assertTrue(np.array_equal(M[:, k], ref), pat)


if __name__ == "__main__":
    unittest.main()
