"""Load a firm-year panel (CSV).  Public datasets are prepared by `iaesp data <name>`.

Required CSV schema (one row per firm and fiscal year)
------------------------------------------------------
firm_id    : any hashable id (ticker, tax code ...)
year       : int fiscal year
industry   : industry label (ICB/GICS/NAICS sector, VSIC level-1 ...)
distress   : 1 in the year the firm becomes distressed (ST/delisting/bankruptcy/
             default/negative equity ...), else 0.  Alternatively give a column
             `distress_year` (NaN for firms that never fail).
<ratio...> : the ratio columns listed in Config.ratios (missing values allowed).
             Ratios the file does not have are simply dropped from the analysis.
"""

from __future__ import annotations

import pandas as pd

from .config import Config


def load(cfg: Config) -> pd.DataFrame:
    if cfg.data_path is None:
        raise ValueError("no data: run `iaesp data us` or pass a CSV with --data")

    df = pd.read_csv(cfg.data_path)
    missing = {"firm_id", "year", "industry"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV lacks required columns: {sorted(missing)}")
    if "distress" not in df.columns:
        if "distress_year" not in df.columns:
            raise ValueError("CSV needs a `distress` (0/1) or `distress_year` column")
        df["distress"] = (df["year"] == df["distress_year"]).astype(int)
    present = [r for r in cfg.ratios if r in df.columns]
    dropped = sorted(set(cfg.ratios) - set(present))
    if dropped:
        print(f"[data] ratios not in file, ignored: {dropped}")
    cfg.ratios = present
    df = df[["firm_id", "year", "industry", *present, "distress"]].copy()
    df["year"] = df["year"].astype(int)
    df["industry"] = df["industry"].astype(str)
    df = df.drop_duplicates(["firm_id", "year"]).sort_values(["firm_id", "year"])
    # drop the years after a firm's first distress event (it has exited the healthy population)
    first = df[df["distress"] == 1].groupby("firm_id")["year"].min()
    df = df[~(df["firm_id"].map(first).fillna(1e9) < df["year"])]
    return df.reset_index(drop=True)
