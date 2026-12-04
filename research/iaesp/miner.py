"""Stratified sequential-pattern miner (SPADE-style vertical join, numpy-vectorized).

Pattern  = tuple of itemsets, e.g. (("DIO_up",), ("ATO_dn", "NPM_dn"), ("ICR_lo",))
Contains = the itemsets occur in order at positions p1 < p2 < ... with p_{k+1}-p_k <= max_gap.

Key idea - *one* depth-first pass returns the support of every pattern in every
stratum (industry x class) at once:

  state[s, p]  = True if the current pattern can end (its last itemset matched) at
                 position p of sequence s.  Keeping *all* end positions (not only the
                 earliest) makes both extensions exact:
  i-extension  (add item j to the last itemset):   state & X[:, :, j]
  s-extension  (append new itemset {j}):           reach & X[:, :, j]
               reach[s, p] = OR_{d=1..max_gap} state[s, p-d]

All candidate items are evaluated together as one (n_items, rows, W) tensor and the
per-stratum counts come from a single matrix product with a one-hot stratum matrix.

Pruning (anti-monotone): a pattern is expanded only if, in at least one stratum g
(each industry and the pooled "ALL" stratum), its support among *distressed*
sequences is >= max(min_sup * n_pos_g, min_count).  Each per-stratum count is
anti-monotone, so the max over strata is too -> no frequent pattern is lost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd


class PatternBudgetExceeded(RuntimeError):
    """Raised when the search space explodes beyond `max_patterns`."""


@dataclass
class MiningResult:
    patterns: list[tuple[tuple[int, ...], ...]]
    counts: np.ndarray  # (n_patterns, n_strata) where strata = groups x {neg,pos}
    groups: list[str]  # group names; column 2*g = negatives, 2*g+1 = positives
    totals: np.ndarray  # (n_strata,) number of sequences per stratum
    vocab: list[str]
    seconds: float
    nodes: int

    def frame(self) -> pd.DataFrame:
        cols = {}
        for g, name in enumerate(self.groups):
            cols[f"neg@{name}"] = self.counts[:, 2 * g]
            cols[f"pos@{name}"] = self.counts[:, 2 * g + 1]
        df = pd.DataFrame(cols)
        df.insert(0, "pattern", [fmt(p, self.vocab) for p in self.patterns])
        df.insert(1, "length", [sum(len(e) for e in p) for p in self.patterns])
        return df


def fmt(p, vocab) -> str:
    return " -> ".join("{" + ", ".join(vocab[i] for i in e) + "}" for e in p)


def _reach(state: np.ndarray, max_gap: int) -> np.ndarray:
    W = state.shape[-1]
    out = np.zeros_like(state)
    for d in range(1, min(max_gap, W - 1) + 1):
        out[..., d:] |= state[..., :-d]
    return out


def mine(
    X: np.ndarray,
    y: np.ndarray,
    group: np.ndarray,
    group_names: list[str],
    vocab: list[str],
    min_sup: float,
    min_count: int,
    max_items: int,
    max_gap: int,
    verbose: bool = True,
    max_patterns: int = 400_000,
) -> MiningResult:
    """X: (n, W, m) bool; y: (n,) 0/1; group: (n,) int codes in [0, len(group_names))."""
    t0 = time.time()
    n, W, m = X.shape
    G = len(group_names) + 1  # + pooled stratum "ALL"
    names = list(group_names) + ["ALL"]
    strata = np.zeros((n, 2 * G), dtype=np.float32)
    strata[np.arange(n), 2 * group + y] = 1
    strata[np.arange(n), 2 * (G - 1) + y] = 1  # every sequence also in ALL
    totals = strata.sum(0)
    need = np.maximum(min_sup * totals[1::2], min_count)  # per-stratum positive threshold
    XT = np.ascontiguousarray(X.transpose(2, 0, 1))  # (m, n, W)

    pats, cnts = [], []
    nodes = 0

    def expand(pattern, last_items, rows, state):
        nonlocal nodes
        nodes += 1
        n_items = sum(len(e) for e in pattern)
        if n_items >= max_items:
            return
        Xr = XT[:, rows, :]  # (m, r, W)
        S = strata[rows]  # (r, 2G)
        # ---- i-extensions (items larger than the last item of the last itemset) ----
        if pattern:
            cand = np.arange(last_items[-1] + 1, m)
            if len(cand):
                new = Xr[cand] & state[None]
                _emit(pattern, cand, new, rows, S, ext="i")
            # ---- s-extensions ----
            reach = _reach(state, max_gap)
            if reach.any():
                new = Xr & reach[None]
                _emit(pattern, np.arange(m), new, rows, S, ext="s")
        else:
            _emit(pattern, np.arange(m), Xr, rows, S, ext="s")

    def _emit(pattern, cand, new, rows, S, ext):
        contains = new.any(-1)  # (c, r)
        c = contains.astype(np.float32) @ S  # (c, 2G)
        ok = (c[:, 1::2] >= need).any(1)
        for k in np.flatnonzero(ok):
            j = int(cand[k])
            if ext == "i":
                p = pattern[:-1] + (pattern[-1] + (j,),)
            else:
                p = pattern + ((j,),)
            pats.append(p)
            cnts.append(c[k])
            if len(pats) > max_patterns:
                raise PatternBudgetExceeded(f"> {max_patterns:,} frequent patterns at min_sup={min_sup}")
            sel = contains[k]
            expand(p, p[-1], rows[sel], new[k][sel])

    root_rows = np.arange(n)
    expand((), (), root_rows, np.ones((n, W), bool))
    counts = np.array(cnts, dtype=np.int64).reshape(-1, 2 * G)
    res = MiningResult(pats, counts, names, totals.astype(np.int64), vocab, time.time() - t0, nodes)
    if verbose:
        print(f"[mine] {len(pats):,} frequent patterns, {nodes:,} nodes, {res.seconds:.1f}s")
    return res


def match(patterns, X: np.ndarray, max_gap: int) -> np.ndarray:
    """(n, n_patterns) bool: does each sequence contain each pattern (same semantics as mine)."""
    n, W, m = X.shape
    out = np.zeros((n, len(patterns)), dtype=bool)
    for k, p in enumerate(patterns):
        state = None
        for e in p:
            cur = X[:, :, list(e)].all(-1)
            state = cur if state is None else (_reach(state, max_gap) & cur)
        out[:, k] = state.any(1)
    return out


def contains_bruteforce(seq: list[set], pattern, max_gap: int) -> bool:
    """Reference implementation used by the unit tests."""

    def rec(k, prev):
        if k == len(pattern):
            return True
        lo = 0 if prev is None else prev + 1
        hi = len(seq) if prev is None else min(len(seq), prev + max_gap + 1)
        return any(set(pattern[k]) <= seq[p] and rec(k + 1, p) for p in range(lo, hi))

    return rec(0, None)
