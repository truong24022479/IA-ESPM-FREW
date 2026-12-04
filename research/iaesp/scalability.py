"""E7 - correctness and efficiency of the stratified sequential-pattern miner (`iaesp e7`).

The main study treats the miner as a black box.  This experiment opens it up:

  E7a  correctness   the vectorised miner against a brute-force reference (enumerate candidate
                     patterns, test every sequence with the plain recursive `contains`):
                     same patterns, same support in every stratum.
  E7b  one pass      one depth-first pass that counts all 11 strata (10 industries + ALL) at once,
                     against mining each stratum separately and then counting the union of the
                     patterns in every stratum (what the contrast statistics need).
  E7c  min_sup       number of frequent patterns, search nodes and runtime as min_sup falls.
  E7d  data size     runtime as the training set grows (25-100 % of the firms).
  E7e  max length    runtime and pattern count as the maximum pattern length grows.
  E7f  SPMF          an independent reference: CM-SPAM from the SPMF library (Fournier-Viger et al.)
                     mines the distressed sequences of every stratum; same patterns, same supports?
                     Needs Java and spmf.jar (`iaesp e7 --parts f --spmf path/to/spmf.jar`).

Everything runs on the training windows of the main run (years <= train_end), with the
settings saved in <out>/results.json.  Nothing here touches the validation or test years.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .config import OUT_DIR
from .experiments import _windows, load_context, log
from .miner import PatternBudgetExceeded, contains_bruteforce, match, mine


def _groups(ws):
    names = sorted(ws.meta["industry"].unique())
    code = ws.meta["industry"].map({g: i for i, g in enumerate(names)}).to_numpy()
    return names, code


def _mine(ws, cfg, *, min_sup=None, max_items=None, groups=True, budget=400_000):
    names, code = _groups(ws) if groups else ([], np.zeros(len(ws.meta), int))
    return mine(
        ws.X,
        ws.meta["y"].to_numpy(),
        code,
        names,
        ws.vocab,
        cfg.min_sup if min_sup is None else min_sup,
        cfg.min_count,
        cfg.max_items if max_items is None else max_items,
        cfg.max_gap,
        verbose=False,
        max_patterns=budget,
    )


def _by_length(res) -> dict:
    lens = pd.Series([sum(len(e) for e in p) for p in res.patterns])
    return {f"len_{k}": int((lens == k).sum()) for k in range(1, 6)}


# ---------------------------------------------------------------- E7a brute force
def bruteforce(X, y, group, n_groups, min_sup, min_count, max_items, max_gap):
    """Reference miner: grow candidates level by level, count each one by testing every
    sequence with the recursive `contains_bruteforce`.  Same pruning rule as `mine`."""
    t0 = time.time()
    n, W, m = X.shape
    seqs = [[set(np.flatnonzero(X[s, p])) for p in range(W)] for s in range(n)]
    G = n_groups + 1
    strata = np.zeros((n, 2 * G), dtype=np.int64)
    strata[np.arange(n), 2 * group + y] = 1
    strata[np.arange(n), 2 * (G - 1) + y] = 1
    need = np.maximum(min_sup * strata.sum(0)[1::2], min_count)
    found: dict = {}
    frontier = [()]
    while frontier:
        nxt = []
        for p in frontier:
            if sum(len(e) for e in p) >= max_items:
                continue
            cands = [p + ((j,),) for j in range(m)]  # s-extension
            if p:  # i-extension: items after the last one of the last itemset
                cands += [p[:-1] + (p[-1] + (j,),) for j in range(p[-1][-1] + 1, m)]
            for c in cands:
                hit = np.fromiter((contains_bruteforce(s, c, max_gap) for s in seqs), bool, n)
                cnt = hit @ strata
                if (cnt[1::2] >= need).any():
                    found[c] = cnt
                    nxt.append(c)
        frontier = nxt
    return found, time.time() - t0


def correctness(ws, cfg, sizes=(300, 600, 1200), max_items=3, seed=0) -> pd.DataFrame:
    """Vectorised miner vs brute force on random subsets of the training windows."""
    names, code = _groups(ws)
    y = ws.meta["y"].to_numpy()
    rng = np.random.default_rng(seed)
    # keep every positive window in the subset so that the distressed strata are not empty
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rows = []
    for n in sizes:
        k_pos = min(len(pos), n // 3)
        idx = np.sort(
            np.concatenate([rng.choice(pos, k_pos, replace=False), rng.choice(neg, n - k_pos, replace=False)])
        )
        X, yy, gg = ws.X[idx], y[idx], code[idx]
        res = mine(X, yy, gg, names, ws.vocab, cfg.min_sup, cfg.min_count, max_items, cfg.max_gap, verbose=False)
        fast = {p: c for p, c in zip(res.patterns, res.counts, strict=True)}
        ref, sec = bruteforce(X, yy, gg, len(names), cfg.min_sup, cfg.min_count, max_items, cfg.max_gap)
        same_set = set(fast) == set(ref)
        same_counts = same_set and all(np.array_equal(fast[p], ref[p]) for p in ref)
        rows.append(
            dict(
                n_sequences=n,
                n_distressed=int(yy.sum()),
                max_items=max_items,
                patterns_fast=len(fast),
                patterns_bruteforce=len(ref),
                identical_patterns=same_set,
                identical_supports=same_counts,
                seconds_fast=res.seconds,
                seconds_bruteforce=sec,
                speedup=sec / max(res.seconds, 1e-9),
            )
        )
        log(f"    n={n}: {len(fast)} vs {len(ref)} patterns, identical={same_counts}, x{rows[-1]['speedup']:.0f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E7b one pass vs per stratum
def one_pass(ws, cfg) -> pd.DataFrame:
    joint = _mine(ws, cfg)
    names = joint.groups  # industries + ALL
    rows, total, seps = [], 0.0, []
    for g, name in enumerate(names):
        sub = ws if name == "ALL" else ws.subset(ws.meta["industry"].to_numpy() == name)
        sep = _mine(sub, cfg, groups=False)
        total += sep.seconds
        seps.append(sep)
        # patterns frequent in stratum g according to the joint pass
        need = max(cfg.min_sup * joint.totals[2 * g + 1], cfg.min_count)
        mask = joint.counts[:, 2 * g + 1] >= need
        mine_j = {p: tuple(joint.counts[k, 2 * g : 2 * g + 2]) for k, p in enumerate(joint.patterns) if mask[k]}
        mine_s = {p: tuple(c[:2]) for p, c in zip(sep.patterns, sep.counts, strict=True)}
        rows.append(
            dict(
                stratum=name,
                sequences=int(joint.totals[2 * g] + joint.totals[2 * g + 1]),
                distressed=int(joint.totals[2 * g + 1]),
                patterns_separate=len(mine_s),
                patterns_joint=len(mine_j),
                identical=mine_s == mine_j,
                seconds_separate=sep.seconds,
            )
        )
    # separate runs only give a pattern's support where it is frequent; shrinkage, Cochran's Q and the
    # pattern types need it in every stratum, so the fair comparison adds one counting pass of the union
    union = sorted({p for r in seps for p in r.patterns})
    t0 = time.time()
    hit = match(union, ws.X, cfg.max_gap)
    names, code = _groups(ws)
    S = np.zeros((len(ws.meta), 2 * (len(names) + 1)), dtype=np.float32)
    yv = ws.meta["y"].to_numpy()
    S[np.arange(len(yv)), 2 * code + yv] = 1
    S[np.arange(len(yv)), 2 * len(names) + yv] = 1
    recount = hit.astype(np.float32).T @ S
    sec_recount = time.time() - t0
    jc = dict(zip(joint.patterns, joint.counts, strict=True))
    same_union = set(union) == set(jc) and all(np.array_equal(jc[p], recount[k]) for k, p in enumerate(union))
    df = pd.DataFrame(rows)
    df.attrs.update(
        seconds_joint=joint.seconds,
        seconds_separate=total,
        seconds_recount=sec_recount,
        union_identical=bool(same_union),
        patterns_joint_total=len(joint.patterns),
    )
    return df


# ---------------------------------------------------------------- E7c-e sweeps
def sweep_min_sup(ws, cfg, values=(0.5, 0.4, 0.3, 0.25, 0.2, 0.15)) -> pd.DataFrame:
    rows = []
    for ms in values:
        try:
            r = _mine(ws, cfg, min_sup=ms)
            rows.append(dict(min_sup=ms, patterns=len(r.patterns), nodes=r.nodes, seconds=r.seconds, **_by_length(r)))
        except PatternBudgetExceeded:
            rows.append(dict(min_sup=ms, patterns=np.nan, nodes=np.nan, seconds=np.nan, budget_exceeded=True))
            break
        log(f"    min_sup={ms}: {len(r.patterns):,} patterns in {r.seconds:.1f}s")
    return pd.DataFrame(rows)


def sweep_fraction(ws, cfg, fracs=(0.25, 0.5, 0.75, 1.0), seeds=(0, 1, 2)) -> pd.DataFrame:
    firms = ws.meta["firm_id"].unique()
    rows = []
    for f in fracs:
        for s in seeds if f < 1 else seeds[:1]:
            keep = np.random.default_rng(s).choice(firms, int(round(f * len(firms))), replace=False)
            sub = ws.subset(ws.meta["firm_id"].isin(keep).to_numpy())
            r = _mine(sub, cfg)
            rows.append(dict(fraction=f, seed=s, sequences=len(sub.meta), patterns=len(r.patterns), seconds=r.seconds))
        log(f"    fraction={f}: {rows[-1]['sequences']:,} sequences, {rows[-1]['seconds']:.1f}s")
    return pd.DataFrame(rows)


def sweep_length(ws, cfg, values=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    rows = []
    for k in values:
        try:
            r = _mine(ws, cfg, max_items=k)
            rows.append(dict(max_items=k, patterns=len(r.patterns), nodes=r.nodes, seconds=r.seconds))
        except PatternBudgetExceeded:
            rows.append(dict(max_items=k, patterns=np.nan, nodes=np.nan, seconds=np.nan))
            break
        log(f"    max_items={k}: {len(r.patterns):,} patterns in {r.seconds:.1f}s")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E7f SPMF reference
def _spmf_write(X: np.ndarray, path: Path) -> None:
    """SPMF sequence format: items 1..m, itemsets end with -1, sequences with -2.  An empty
    year gets a placeholder item m+1 so that gaps are measured in years, as in `mine`."""
    n, W, m = X.shape
    with open(path, "w") as f:
        for s in range(n):
            parts = []
            for p in range(W):
                items = np.flatnonzero(X[s, p]) + 1
                parts.append(" ".join(map(str, items if len(items) else [m + 1])) + " -1")
            f.write(" ".join(parts) + " -2\n")


def _spmf_read(path: Path, m: int) -> dict:
    out = {}
    for line in open(path):
        if "#SUP:" not in line:
            continue
        body, sup = line.split("#SUP:")
        pat, cur = [], []
        for tok in body.split():
            if tok == "-1":
                pat.append(tuple(cur))
                cur = []
            else:
                cur.append(int(tok) - 1)
        if not any(m in e for e in pat):  # drop patterns that use the placeholder
            out[tuple(pat)] = int(sup.split()[0])
    return out


def _cm_spam(X, need, cfg, jar, java, tmp: Path):
    """Run SPMF CM-SPAM with the same min support, max pattern length (items) and max gap."""
    k = math.ceil(need - 1e-9)  # smallest count that passes count >= need
    rel = (k - 0.5) / len(X)  # SPMF uses ceil(rel * n) = k
    inp, outp = tmp / "in.txt", tmp / "out.txt"
    _spmf_write(X, inp)
    args = ["CM-SPAM", str(inp), str(outp), f"{rel:.10f}", "1", str(cfg.max_items), "", str(cfg.max_gap), "false"]
    t0 = time.time()
    r = subprocess.run([java, "-Xmx4g", "-jar", str(jar), "run", *args], capture_output=True, text=True, check=True)
    wall = time.time() - t0
    ms = re.search(r"Total time ~ (\d+) ms", r.stdout)
    return _spmf_read(outp, X.shape[2]), (int(ms.group(1)) / 1000 if ms else float("nan")), wall


def against_spmf(ws, cfg, jar, java="java", gaps=(1, 2)) -> pd.DataFrame:
    """Mine the distressed sequences of every stratum with `mine` and with SPMF CM-SPAM and
    compare patterns and supports: the main max_gap in every stratum, other gaps on ALL."""
    y = ws.meta["y"].to_numpy()
    ind = ws.meta["industry"].to_numpy()
    runs = [(g, cfg.max_gap) for g in sorted(set(ind))] + [("ALL", gap) for gap in gaps]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, gap in runs:
            c = dataclasses.replace(cfg, max_gap=gap)
            mask = (y == 1) & ((ind == name) if name != "ALL" else True)
            need = max(c.min_sup * mask.sum(), c.min_count)
            ours = _mine(ws.subset(mask), c, groups=False)
            mine_o = {p: int(n[1]) for p, n in zip(ours.patterns, ours.counts, strict=True)}
            ref, sec, wall = _cm_spam(ws.X[mask], need, c, jar, java, Path(tmp))
            rows.append(
                dict(
                    stratum=name,
                    max_gap=gap,
                    distressed=int(mask.sum()),
                    patterns_iaesp=len(mine_o),
                    patterns_spmf=len(ref),
                    identical=mine_o == ref,
                    seconds_iaesp=ours.seconds,
                    seconds_spmf=sec,
                    seconds_spmf_with_jvm=wall,
                )
            )
            log(f"    {name} gap={gap}: {len(mine_o)} vs {len(ref)} patterns, identical={mine_o == ref}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- driver
def run(out_dir: str | Path = OUT_DIR, parts: str = "abcde", spmf: str | None = None, java: str = "java") -> dict:
    T0 = time.time()
    ctx = load_context(out_dir)
    cfg = ctx["cfg"]
    xo = ctx["out"] / "experiments"
    xo.mkdir(parents=True, exist_ok=True)
    S, _ = _windows(ctx, cfg)
    tr = S["train"]
    log(f"E7 on {len(tr.meta):,} training sequences, {len(tr.vocab)} items, min_sup={cfg.min_sup}")
    path = xo / "e7_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    summary.update(train_sequences=len(tr.meta), items=len(tr.vocab), min_sup=cfg.min_sup)

    if "a" in parts:
        log("E7a correctness against brute force")
        a = correctness(tr, cfg)
        a.to_csv(xo / "e7a_correctness.csv", index=False)
        summary.update(
            bruteforce_identical=bool(a["identical_supports"].all()), bruteforce_max_speedup=float(a["speedup"].max())
        )

    if "b" in parts:
        log("E7b one pass over all strata vs one run per stratum")
        b = one_pass(tr, cfg)
        b.to_csv(xo / "e7b_one_pass.csv", index=False)
        log(
            f"    joint {b.attrs['seconds_joint']:.1f}s vs separate {b.attrs['seconds_separate']:.1f}s"
            f" + recount {b.attrs['seconds_recount']:.1f}s (identical={b.attrs['union_identical']})"
        )
        summary.update(
            one_pass_identical=bool(b["identical"].all()),
            seconds_joint=b.attrs["seconds_joint"],
            seconds_separate=b.attrs["seconds_separate"],
            seconds_recount=b.attrs["seconds_recount"],
            one_pass_union_identical=b.attrs["union_identical"],
            patterns_joint=b.attrs["patterns_joint_total"],
        )

    sweeps = {}
    for key, title, fn, fname in [
        ("c", "E7c min_sup sweep", sweep_min_sup, "e7c_min_sup.csv"),
        ("d", "E7d data size", sweep_fraction, "e7d_data_size.csv"),
        ("e", "E7e max pattern length", sweep_length, "e7e_max_items.csv"),
    ]:
        if key in parts:
            log(title)
            sweeps[key] = fn(tr, cfg)
            sweeps[key].to_csv(xo / fname, index=False)
    if len(sweeps) == 3:
        plots.scalability(sweeps["c"], sweeps["d"], sweeps["e"], ctx["out"] / "figures" / "15_scalability.png")

    if "f" in parts:
        if not spmf:
            raise SystemExit("E7f needs --spmf path/to/spmf.jar (and Java 25+ on PATH, or --java)")
        log("E7f SPMF CM-SPAM as an independent reference")
        f = against_spmf(tr, cfg, spmf, java)
        f.to_csv(xo / "e7f_spmf.csv", index=False)
        summary.update(
            spmf_identical=bool(f["identical"].all()),
            spmf_runs=len(f),
            spmf_seconds_iaesp=float(f["seconds_iaesp"].sum()),
            spmf_seconds_spmf=float(f["seconds_spmf"].sum()),
        )

    if set("abcde") <= set(parts):
        summary["runtime_min"] = (time.time() - T0) / 60
    log(f"E7 ({parts}) done in {(time.time() - T0) / 60:.1f} min")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
