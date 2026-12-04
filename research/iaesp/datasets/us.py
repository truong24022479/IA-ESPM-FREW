"""US listed companies, 1999-2018 (NYSE + NASDAQ), Chapter 7 / Chapter 11 filings.

Source
------
Lombardo, Pellegrino, Adosoglou, Cagnoni, Pardalos & Poggi (2022), "Machine Learning
for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks",
Future Internet 14(8):244.  https://github.com/sowide/bankruptcy_dataset (CC BY 4.0).
78,682 firm-years, Compustat items X1..X18, SIC Division + MajorGroup.

Two problems in the published CSV, both fixed here and both verified on the data
------------------------------------------------------------------------------
1. Number formatting.  Values are USD millions with three decimals, but in about 30% of
   the cells the decimal point was lost ("511.267" -> "511267").  Reading every value
   with a dot as-is and every value without a dot as /1000 makes four accounting
   identities hold in >= 99.996% of rows, at most 3 of 78,682 rows fail (vs 41-96% on
   the raw numbers), see `check_identities`.
2. Column order.  The X1..X18 order in the file is NOT the one in the paper's Table 2
   (under that table "receivables = net income + inventory" would hold in 99.9% of
   rows).  The mapping below is identified from the data:
     sales == revenue            (X14 == X17)
     revenue = COGS + gross profit       (X17 = X3 + X8)
     revenue = opex + EBITDA             (X17 = X18 + X7)
     EBITDA  = EBIT + D&A                (X7  = X6 + X5)
   and, for the balance-sheet items, from dominance (total assets >= every other
   stock item in 95-100% of rows, total liabilities >= LTD and current liabilities in
   100%, current assets >= inventory and receivables in 100%), sign (only net income
   and retained earnings are ever negative; net income tracks EBIT, rho = 0.82) and
   decimals (market value = price x shares has 4 decimals).

Label
-----
`status_label` is a firm-level flag; by the dataset's definition the last fiscal year
of a failed firm is the year *before* its Chapter 7/11 filing, and those statements are
public before the filing.  So the event year is the filing year F = last fiscal year + 1:
an event row (firm, F, distress = 1, no ratios) is appended, every fiscal year is an
observation, and y = 1 when the filing falls in (t, t + 2].  The status of a firm's last
statement also tells whether it filed in the following year -> `outcome_lag = 1`.

Industries
----------
SIC major groups mapped to 10 sectors (construction, with only 2 failures, joins
"Services & Other"); financial firms (SIC 60-67) are excluded, as is
standard in distress studies (their balance sheets are not comparable).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://raw.githubusercontent.com/sowide/bankruptcy_dataset/main/american_bankruptcy_dataset.csv"
RAW_NAME = "american_bankruptcy_dataset.csv"
OUT_NAME = "us_firms.csv"
# observation years t: train <= 2010, validation 2011-2013, test 2014-2017 (filings up to 2019)
SPLIT = {"train_end": 2010, "valid_end": 2013}
# real distress symptoms are strongly correlated (ROA, retained earnings, market value and
# EBITDA coverage fall together), so min_sup 0.15 explodes the search at 4 items; 0.25 keeps
# mining ~30 s per pass.  Fixed a priori for tractability, not tuned on validation/test.
CONFIG = {**SPLIT, "min_sup": 0.25, "outcome_lag": 1}
MARKET = "US (NYSE + NASDAQ), 1999-2018"

COLUMNS = {
    "X1": "current_assets",
    "X2": "total_assets",
    "X3": "cogs",
    "X4": "long_term_debt",
    "X5": "dep_amort",
    "X6": "ebit",
    "X7": "ebitda",
    "X8": "gross_profit",
    "X9": "inventory",
    "X10": "current_liabilities",
    "X11": "net_income",
    "X12": "retained_earnings",
    "X13": "receivables",
    "X14": "net_sales",
    "X15": "market_value",
    "X16": "total_liabilities",
    "X17": "total_revenue",
    "X18": "operating_expenses",
}


def sector(sic2: int) -> str | None:
    """2-digit SIC major group -> sector (None = excluded)."""
    if 60 <= sic2 <= 67:
        return None  # finance, insurance, real estate
    if 10 <= sic2 <= 14 or sic2 == 29:
        return "Energy & Mining"
    if sic2 == 28:
        return "Pharma & Chemicals"
    if sic2 in (35, 36):
        return "Machinery & Electronics"
    if sic2 == 38:
        return "Instruments & Medical"
    if 20 <= sic2 <= 39:
        return "Other Manufacturing"
    if 40 <= sic2 <= 47:
        return "Transportation"
    if sic2 in (48, 49):
        return "Telecom & Utilities"
    if 50 <= sic2 <= 59:
        return "Wholesale & Retail"
    if sic2 == 73:
        return "Software & IT Services"
    return "Services & Other"  # agriculture 01-09, construction 15-17 (2 failures), services 70-89, public admin


def download(raw_dir: Path, refresh: bool = False) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / RAW_NAME
    if refresh or not path.exists():
        print(f"[data] downloading {URL}")
        urllib.request.urlretrieve(URL, path)  # noqa: S310 (fixed https URL)
    return path


def read_raw(path: Path) -> pd.DataFrame:
    """Read the CSV as text and undo the lost-decimal-point formatting (-> USD millions)."""
    raw = pd.read_csv(path, dtype=str)
    out = raw[["company_name", "fyear", "status_label", "MajorGroup"]].copy()
    for x, name in COLUMNS.items():
        s = raw[x].str.strip()
        v = pd.to_numeric(s, errors="coerce")
        out[name] = v.where(s.str.contains(".", regex=False), v / 1000.0)
    out["year"] = pd.to_numeric(out.pop("fyear")).astype(int)
    out["sic2"] = pd.to_numeric(out.pop("MajorGroup"), errors="coerce").astype("Int64")
    return out


def check_identities(df: pd.DataFrame, rtol: float = 0.01) -> dict[str, float]:
    """Share of rows satisfying each accounting identity used to decode the columns."""

    def close(a, b):
        return float((np.isclose(a, b, rtol=rtol) | (np.abs(a - b) < 0.01)).mean())

    return {
        "sales == revenue": close(df.net_sales, df.total_revenue),
        "revenue = COGS + gross profit": close(df.total_revenue, df.cogs + df.gross_profit),
        "revenue = opex + EBITDA": close(df.total_revenue, df.operating_expenses + df.ebitda),
        "EBITDA = EBIT + D&A": close(df.ebitda, df.ebit + df.dep_amort),
        "total assets >= current assets": float((df.total_assets >= df.current_assets - 1e-6).mean()),
        "total liabilities >= current liabilities": float(
            (df.total_liabilities >= df.current_liabilities - 1e-6).mean()
        ),
    }


def _div(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b > 0)).replace([np.inf, -np.inf], np.nan)


def to_panel(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["industry"] = df["sic2"].map(lambda s: None if pd.isna(s) else sector(int(s)))
    df = df[df["industry"].notna()]
    df = df.sort_values(["company_name", "year"]).drop_duplicates(["company_name", "year"])

    sales = df["net_sales"]
    prev = df.groupby("company_name")["net_sales"].shift()
    consecutive = df.groupby("company_name")["year"].diff().eq(1)

    p = pd.DataFrame(
        {
            "firm_id": df["company_name"],
            "year": df["year"],
            "industry": df["industry"],
            "roa": _div(df.net_income, df.total_assets),
            "net_margin": _div(df.net_income, sales),
            "current_ratio": _div(df.current_assets, df.current_liabilities),
            "leverage": _div(df.total_liabilities, df.total_assets),
            "asset_turnover": _div(sales, df.total_assets),
            "sales_growth": _div(sales - prev, prev).where(consecutive),
            "receivable_days": 365 * _div(df.receivables, sales),
            "inventory_days": 365 * _div(df.inventory, df.cogs),
            "retained_to_assets": _div(df.retained_earnings, df.total_assets),
            "working_capital": _div(df.current_assets - df.current_liabilities, df.total_assets),
            "market_to_liab": _div(df.market_value, df.total_liabilities),
            "ebitda_to_liab": _div(df.ebitda, df.total_liabilities),
        }
    )
    p["distress"] = 0
    failed = (
        df[df["status_label"].eq("failed")]
        .groupby("company_name")
        .agg(year=("year", "max"), industry=("industry", "last"))
    )
    events = pd.DataFrame(
        {"firm_id": failed.index, "year": failed["year"].to_numpy() + 1, "industry": failed["industry"].to_numpy()}
    ).assign(distress=1)
    p = pd.concat([p, events], ignore_index=True).sort_values(["firm_id", "year"])
    return p.reset_index(drop=True)


def prepare(data_dir: Path, refresh: bool = False) -> Path:
    raw = read_raw(download(data_dir / "raw", refresh))
    ids = check_identities(raw)
    print("[data] accounting identities after decoding: " + ", ".join(f"{k} {v:.1%}" for k, v in ids.items()))
    panel = to_panel(raw)
    out = data_dir / OUT_NAME
    panel.to_csv(out, index=False)
    print(
        f"[data] {out}: {len(panel):,} firm-years, {panel.firm_id.nunique():,} firms, "
        f"{int(panel.distress.sum())} bankruptcy filings (event rows), {panel.industry.nunique()} sectors, "
        f"statements {panel.year.min()}-{panel[panel.distress == 0].year.max()}"
    )
    return out
