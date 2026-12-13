from datetime import date, timedelta

import pytest
from polars.testing import assert_frame_equal

from src.ingest.point_in_time import build_filing_table

QUARTER_ENDS = [(3, 31), (6, 30), (9, 30), (12, 31)]


class Filer:
    """Builds a minimal Company Facts payload, one filing at a time."""

    def __init__(self) -> None:
        self.facts: dict = {"facts": {}}

    def add(
        self, tag, end, val, filed, accn, start=None, form="10-Q", taxonomy="us-gaap"
    ) -> None:
        unit = "shares" if "Shares" in tag else "USD"
        tags = self.facts["facts"].setdefault(taxonomy, {})
        rows = tags.setdefault(tag, {"units": {}})["units"].setdefault(unit, [])
        row = {"end": str(end), "val": val, "filed": str(filed), "accn": accn}
        row["form"] = form
        if start:
            row["start"] = str(start)
        rows.append(row)


def quarterly_history(filer: Filer, through: date = date(2023, 9, 30)) -> Filer:
    """Calendar-year filer: each report carries YTD and prior-year YTD figures."""
    revenue = {2020: 100, 2021: 100, 2022: 100, 2023: 110}
    income = {2020: 10, 2021: 10, 2022: 10, 2023: 11}
    equity = {2021: 400, 2022: 400, 2023: 500}
    for year in [2021, 2022, 2023]:
        for quarter, (month, day) in enumerate(QUARTER_ENDS, start=1):
            end = date(year, month, day)
            if end > through:
                return filer
            filed = end + timedelta(days=32)
            accn = f"{year}Q{quarter}"
            form = "10-K" if quarter == 4 else "10-Q"
            for tag, per_quarter in [
                ("Revenues", revenue),
                ("NetIncomeLoss", income),
                ("IncomeTaxExpenseBenefit", {y: 2 for y in revenue}),
            ]:
                for y in [year, year - 1]:
                    filer.add(
                        tag,
                        date(y, month, day),
                        per_quarter[y] * quarter,
                        filed,
                        accn,
                        start=date(y, 1, 1),
                        form=form,
                    )
            for tag, value in [
                ("Assets", 1000),
                ("StockholdersEquity", equity[year]),
                ("LongTermDebt", 200),
            ]:
                filer.add(tag, end, value, filed, accn, form=form)
            filer.add(
                "WeightedAverageNumberOfDilutedSharesOutstanding",
                end,
                50,
                filed,
                accn,
                start=date(year, 1, 1),
                form=form,
            )
    return filer


def row_for(table, period_end: date) -> dict:
    rows = table.filter(table["period_end"] == period_end).to_dicts()
    assert len(rows) == 1
    return rows[0]


def test_trailing_year_metrics_from_year_to_date_figures() -> None:
    table = build_filing_table(quarterly_history(Filer()).facts, "XYZ", [])
    row = row_for(table, date(2023, 6, 30))

    assert row["filed"] == date(2023, 8, 1)
    assert row["revenue_ttm"] == 420  # FY2022 400 + H1 220 - prior H1 200
    assert row["net_income_ttm"] == 42
    assert row["revenue_yoy"] == pytest.approx(0.05)
    assert row["pretax_margin_ttm"] == pytest.approx(50 / 420)  # income + tax
    assert row["roe_ttm"] == pytest.approx(42 / 450)
    assert row["debt_to_assets"] == pytest.approx(0.2)
    assert row["shares_adj"] == 50


def test_truncating_to_a_cutoff_leaves_earlier_rows_identical() -> None:
    full = build_filing_table(quarterly_history(Filer()).facts, "XYZ", [])
    cut = quarterly_history(Filer(), through=date(2022, 9, 30))
    truncated = build_filing_table(cut.facts, "XYZ", [])

    cutoff = truncated["filed"].max()
    assert_frame_equal(full.filter(full["filed"] <= cutoff), truncated)


def test_restatement_applies_only_from_its_own_filing_date() -> None:
    filer = quarterly_history(Filer())
    before = build_filing_table(filer.facts, "XYZ", [])
    # The Q3 2023 report restates the first half of 2022 from 20 to 8.
    filer.add(
        "NetIncomeLoss",
        date(2022, 6, 30),
        8,
        date(2023, 11, 1),
        "2023Q3",
        start=date(2022, 1, 1),
    )
    after = build_filing_table(filer.facts, "XYZ", [])

    cutoff = date(2023, 10, 31)
    assert_frame_equal(
        after.filter(after["filed"] <= cutoff), before.filter(before["filed"] <= cutoff)
    )


def test_late_filing_for_an_old_period_does_not_replace_newer_data() -> None:
    filer = quarterly_history(Filer())
    filer.add("Assets", date(2021, 3, 31), 9999, date(2023, 12, 1), "late")

    table = build_filing_table(filer.facts, "XYZ", [])

    assert table["period_end"].max() == date(2023, 9, 30)
    assert date(2023, 12, 1) not in table["filed"].to_list()


def test_share_count_uses_only_the_filing_period_and_later_splits() -> None:
    filer = quarterly_history(Filer())
    # A 10-for-1 split, then a filing that restates the prior-year share count.
    filer.add(
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        date(2022, 9, 30),
        500,
        date(2023, 11, 1),
        "2023Q3",
        start=date(2022, 1, 1),
    )
    splits = [(date(2023, 10, 15), 10.0)]

    table = build_filing_table(filer.facts, "XYZ", splits)

    # Filed before the split: scaled up to match the adjusted price history.
    assert row_for(table, date(2023, 6, 30))["shares_adj"] == 500
    # Filed after the split: already restated, so not scaled again.
    assert row_for(table, date(2023, 9, 30))["shares_adj"] == 50


def test_cover_page_shares_are_adjusted_from_their_measurement_date() -> None:
    filer = quarterly_history(Filer())
    filer.add(
        "EntityCommonStockSharesOutstanding",
        date(2023, 7, 20),
        60,
        date(2023, 8, 1),
        "2023Q2",
        taxonomy="dei",
    )

    table = build_filing_table(filer.facts, "XYZ", [(date(2023, 7, 25), 2.0)])

    assert row_for(table, date(2023, 6, 30))["shares_adj"] == 120


def test_non_positive_equity_gives_no_return_on_equity() -> None:
    filer = quarterly_history(Filer())
    filer.add("StockholdersEquity", date(2023, 6, 30), -5, date(2023, 8, 1), "2023Q2")
    rows = filer.facts["facts"]["us-gaap"]["StockholdersEquity"]["units"]["USD"]
    rows[:] = [r for r in rows if not (r["accn"] == "2023Q2" and r["val"] == 500)]

    table = build_filing_table(filer.facts, "XYZ", [])

    assert row_for(table, date(2023, 6, 30))["roe_ttm"] is None


@pytest.mark.parametrize("ticker", ["JPM", "BAC", "GS", "CAT", "DE"])
def test_debt_ratio_is_empty_where_debt_is_not_comparable(ticker) -> None:
    table = build_filing_table(quarterly_history(Filer()).facts, ticker, [])

    assert table["debt_to_assets"].null_count() == len(table)


def test_short_term_debt_is_added_once() -> None:
    filer = quarterly_history(Filer())
    for tag, value in [("ShortTermBorrowings", 100), ("CommercialPaper", 40)]:
        filer.add(tag, date(2023, 6, 30), value, date(2023, 8, 1), "2023Q2")

    table = build_filing_table(filer.facts, "XYZ", [])

    assert row_for(table, date(2023, 6, 30))["debt_to_assets"] == pytest.approx(0.3)


def test_revenue_tag_switch_is_stitched_by_period() -> None:
    filer = quarterly_history(Filer())
    gaap = filer.facts["facts"]["us-gaap"]
    rows = gaap["Revenues"]["units"]["USD"]
    old = [r for r in rows if r["end"] < "2022"]
    rows[:] = [r for r in rows if r["end"] >= "2022"]
    gaap["SalesRevenueNet"] = {"units": {"USD": old}}

    table = build_filing_table(filer.facts, "XYZ", [])

    assert row_for(table, date(2023, 6, 30))["revenue_yoy"] == pytest.approx(0.05)


def test_missing_share_count_is_empty() -> None:
    filer = quarterly_history(Filer())
    del filer.facts["facts"]["us-gaap"][
        "WeightedAverageNumberOfDilutedSharesOutstanding"
    ]

    table = build_filing_table(filer.facts, "V", [])

    assert table["shares_adj"].null_count() == len(table)


def test_cover_shares_dated_at_period_end_are_already_split_adjusted() -> None:
    # SHW, April 2021: restated count, stamped with the pre-split quarter end.
    filer = quarterly_history(Filer())
    filer.add(
        "EntityCommonStockSharesOutstanding",
        date(2023, 6, 30),
        150,
        date(2023, 8, 1),
        "2023Q2",
        taxonomy="dei",
    )

    table = build_filing_table(filer.facts, "XYZ", [(date(2023, 7, 1), 3.0)])

    assert row_for(table, date(2023, 6, 30))["shares_adj"] == 150


def test_net_revenue_outranks_the_gross_contract_figure() -> None:
    # MA, 2018: the contract-revenue tag held revenue before rebates.
    filer = quarterly_history(Filer())
    gaap = filer.facts["facts"]["us-gaap"]
    net = gaap.pop("Revenues")["units"]["USD"]
    gaap["SalesRevenueNet"] = {"units": {"USD": net}}
    gross = [{**r, "val": r["val"] * 2} for r in net if r["accn"] == "2023Q2"]
    tag = "RevenueFromContractWithCustomerExcludingAssessedTax"
    gaap[tag] = {"units": {"USD": gross}}

    table = build_filing_table(filer.facts, "XYZ", [])

    assert row_for(table, date(2023, 6, 30))["revenue_ttm"] == 420


def test_trailing_year_is_empty_when_its_parts_use_different_bases() -> None:
    # After a divestiture the prior-year quarter is restated, the old full year
    # is not, so adding them would mix two different businesses.
    filer = quarterly_history(Filer())
    for row in filer.facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"]:
        if row["accn"] == "2023Q1" and row["end"] == "2022-03-31":
            row["val"] = 40

    table = build_filing_table(filer.facts, "XYZ", [])

    row = row_for(table, date(2023, 3, 31))
    assert row["revenue_ttm"] is None
    assert row["revenue_yoy"] is None
    assert row["pretax_margin_ttm"] is None
    assert row["net_income_ttm"] == 41


TRAILING = ["revenue_ttm", "net_income_ttm", "roe_ttm", "pretax_margin_ttm"]


def test_trailing_year_is_empty_while_it_still_contains_a_spun_off_business() -> None:
    spinoff = [(date(2022, 5, 10), 1.05)]

    table = build_filing_table(quarterly_history(Filer()).facts, "XYZ", spinoff)

    before = row_for(table, date(2022, 3, 31))  # filed before the spin-off
    assert all(before[c] is not None for c in TRAILING)
    straddling = row_for(table, date(2022, 6, 30))
    assert all(straddling[c] is None for c in [*TRAILING, "revenue_yoy"])
    assert straddling["debt_to_assets"] == pytest.approx(0.2)  # a balance, not a flow
    clear = row_for(table, date(2023, 6, 30))  # trailing year wholly afterwards
    assert all(clear[c] is not None for c in TRAILING)


def test_an_ordinary_split_leaves_the_trailing_year_alone() -> None:
    split = [(date(2022, 5, 10), 2.0)]

    table = build_filing_table(quarterly_history(Filer()).facts, "XYZ", split)

    assert row_for(table, date(2022, 6, 30))["net_income_ttm"] == 40


def split_revenue_tags(filer: Filer, old_scale: float = 1.0) -> list:
    """Move pre-2022 revenue to an older tag, optionally rescaled."""
    gaap = filer.facts["facts"]["us-gaap"]
    rows = gaap["Revenues"]["units"]["USD"]
    old = [{**r, "val": r["val"] * old_scale} for r in rows if r["end"] < "2022"]
    rows[:] = [r for r in rows if r["end"] >= "2022"]
    gaap["SalesRevenueNet"] = {"units": {"USD": old}}
    return old


def test_growth_is_empty_across_revenue_tags_that_disagree() -> None:
    filer = quarterly_history(Filer())
    old = split_revenue_tags(filer)
    # Where both tags report Q1 2022 they differ by 20%: not the same measure.
    old.append(
        {
            "start": "2022-01-01",
            "end": "2022-03-31",
            "val": 80,
            "filed": "2022-05-02",
            "accn": "2022Q1",
            "form": "10-Q",
        }
    )

    table = build_filing_table(filer.facts, "XYZ", [])

    row = row_for(table, date(2023, 6, 30))
    assert row["revenue_yoy"] is None
    assert row["revenue_ttm"] == 420


def test_large_growth_across_unverifiable_tags_is_empty() -> None:
    filer = quarterly_history(Filer())
    split_revenue_tags(filer, old_scale=0.25)  # no period has both tags

    table = build_filing_table(filer.facts, "XYZ", [])

    assert row_for(table, date(2023, 6, 30))["revenue_yoy"] is None
