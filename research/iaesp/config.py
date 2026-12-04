"""Central configuration for the IA-ESP early-warning pipeline.

Every tunable used anywhere in the pipeline lives here, so an experiment is
fully described by one `Config` object (it is also dumped to <out>/results.json).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

# Default locations, relative to the repository root (where the commands are run).
DATA_DIR = "research/data"  # datasets written by `iaesp data`
OUT_DIR = "research/outputs"  # everything written by `iaesp run`, read by the web app

# Financial ratios used throughout. Short codes are used as item prefixes.
RATIOS: dict[str, str] = {
    "roa": "ROA",  # return on assets
    "net_margin": "NPM",  # net profit margin
    "current_ratio": "CR",  # current assets / current liabilities
    "leverage": "LEV",  # total debt / total assets
    "interest_cov": "ICR",  # EBIT / interest expense
    "asset_turnover": "ATO",  # sales / total assets
    "ocf_to_debt": "OCF",  # operating cash flow / total debt
    "sales_growth": "SG",  # YoY sales growth
    "receivable_days": "DSO",  # days sales outstanding
    "inventory_days": "DIO",  # days inventory outstanding
    # Altman-style ratios
    "retained_to_assets": "RE",  # retained earnings / total assets
    "working_capital": "WC",  # (current assets - current liabilities) / total assets
    "market_to_liab": "MVL",  # market value of equity / total liabilities
    "ebitda_to_liab": "EBD",  # EBITDA / total liabilities (cash-flow coverage proxy)
}


@dataclass
class Config:
    # ---------------- data ----------------
    data_path: str | None = None  # firm-year CSV in the documented schema (data_io)
    dataset: str | None = None  # name of the public dataset the CSV came from (iaesp.datasets)
    seed: int = 42
    ratios: list[str] = field(default_factory=lambda: list(RATIOS))  # reduced to those present in the CSV

    # ---------------- preprocessing ----------------
    winsor_q: float = 0.01  # winsorize each ratio at [q, 1-q] per industry
    min_peer_group: int = 30  # industry-year peers needed, else back off to year-wide

    # ---------------- symbolization ----------------
    low_q: float = 0.20  # percentile rank <= low_q  -> "<ratio>_lo"
    high_q: float = 0.80  # percentile rank >= high_q -> "<ratio>_hi"
    use_change_items: bool = True  # add "<ratio>_dn" / "<ratio>_up" for YoY change

    # ---------------- sequences / labels ----------------
    window: int = 4  # years of history in each sequence (W)
    horizon: int = 2  # y=1 if distress happens in (t, t+horizon]
    outcome_lag: int = 0  # the outcome is known this many years past a firm's last statement
    min_history: int = 2  # min observed years inside the window
    train_end: int = 2015  # observation year t <= train_end -> train
    valid_end: int = 2018  # train_end < t <= valid_end -> validation; rest -> test

    # ---------------- mining ----------------
    min_sup: float = 0.15  # min support in the distressed class of >=1 stratum
    min_count: int = 8  # ... and at least this many distressed sequences
    max_items: int = 4  # total items in a pattern
    max_gap: int = 2  # max distance (years) between consecutive elements

    # ---------------- contrast statistics ----------------
    min_gr: float = 3.0  # growth-rate threshold rho
    alpha_fdr: float = 0.05  # Benjamini-Hochberg level
    shrink_m: float = 20.0  # Bayesian shrinkage strength toward global supports
    productive_margin: float = 0.10  # pattern must beat each sub-pattern's GR by 10%
    top_k: int = 40  # patterns kept per industry for scoring

    # ---------------- evaluation ----------------
    n_boot: int = 500  # firm-clustered bootstrap resamples
    alarm_fpr: float = 0.10  # alarm threshold = this FPR on validation negatives

    # ---------------- io ----------------
    out_dir: str = OUT_DIR

    @property
    def out(self) -> Path:
        return Path(self.out_dir)

    def to_dict(self) -> dict:
        return asdict(self)
