"""US adapter: lost-decimal decoding, column identities, sectors and labels."""

import numpy as np

from iaesp.datasets import us

HEADER = "company_name,fyear,status_label," + ",".join(f"X{i}" for i in range(1, 19)) + ",Division,MajorGroup\n"


def _row(name, year, status, v, major="37", dotted=True):
    """v: dict of named values in USD millions; dotted=False drops the decimal point (the file's defect)."""
    vals = [v[us.COLUMNS[f"X{i}"]] for i in range(1, 19)]
    txt = [f"{x:.3f}" if dotted else f"{x:.3f}".replace(".", "") for x in vals]
    return f"{name},{year}.0,{status}," + ",".join(txt) + f",D,{major}\n"


def _firm_values(scale=1.0, ni=5.0):
    sales, cogs, opex, da, ebit_ = 100.0, 60.0, 80.0, 4.0, 16.0
    return {
        "current_assets": 50 * scale,
        "total_assets": 120 * scale,
        "cogs": cogs,
        "long_term_debt": 20 * scale,
        "dep_amort": da,
        "ebit": ebit_,
        "ebitda": ebit_ + da,
        "gross_profit": sales - cogs,
        "inventory": 10 * scale,
        "current_liabilities": 25 * scale,
        "net_income": ni,
        "retained_earnings": 30 * scale,
        "receivables": 15 * scale,
        "net_sales": sales,
        "market_value": 90 * scale,
        "total_liabilities": 60 * scale,
        "total_revenue": sales,
        "operating_expenses": opex,
    }


def test_decoding_and_panel(tmp_path):
    p = tmp_path / "raw.csv"
    p.write_text(
        HEADER
        + _row("C_1", 2000, "alive", _firm_values(), dotted=True)
        + _row("C_1", 2001, "alive", _firm_values(), dotted=False)  # same numbers, decimal point lost
        + _row("C_2", 2000, "failed", _firm_values(ni=-8), major="73")
        + _row("C_2", 2001, "failed", _firm_values(ni=-20), major="73", dotted=False)
        + _row("C_3", 2001, "alive", _firm_values(), major="61"),  # bank -> excluded
        encoding="utf-8",
    )
    raw = us.read_raw(p)
    a, b = raw.iloc[0], raw.iloc[1]
    assert np.isclose(a.total_assets, b.total_assets) and np.isclose(b.total_assets, 120.0)
    assert all(v == 1.0 for v in us.check_identities(raw).values())

    panel = us.to_panel(raw)
    assert set(panel.firm_id) == {"C_1", "C_2"}  # financial firm dropped
    assert panel.set_index("firm_id").loc["C_2", "industry"].iloc[0] == "Software & IT Services"
    # the filing year (last statement + 1) is an event row; every statement year is an observation
    lab = panel.set_index(["firm_id", "year"])["distress"]
    assert lab[("C_2", 2002)] == 1 and lab[("C_2", 2001)] == 0 and lab[("C_1", 2001)] == 0
    assert np.isnan(panel.set_index(["firm_id", "year"]).loc[("C_2", 2002), "roa"])  # event row has no statement
    assert ("C_1", 2002) not in lab.index  # alive firms get no event row
    r = panel.set_index(["firm_id", "year"]).loc[("C_1", 2001)]
    assert np.isclose(r.roa, 5 / 120) and np.isclose(r.leverage, 0.5) and np.isclose(r.current_ratio, 2.0)
    assert np.isclose(r.sales_growth, 0.0)


def test_sector_mapping():
    assert us.sector(62) is None
    assert us.sector(28) == "Pharma & Chemicals"
    assert us.sector(29) == "Energy & Mining"
    assert us.sector(16) == "Services & Other"
    assert us.sector(73) == "Software & IT Services"
