from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.backtest.ablation import evaluate_pass_rule, shuffle_within_date, simulate

DAYS = [date(2024, 1, 1) + timedelta(days=i) for i in range(41)]


def price_table() -> pl.DataFrame:
    # UP doubles over the first 20 days after halving on day 10; FLAT never moves.
    up = [100.0] * 41
    for i in range(10, 41):
        up[i] = 50.0 if i == 10 else 200.0
    return pl.DataFrame({"date": DAYS, "UP": up, "FLAT": [100.0] * 41})


def scores(order: dict[int, str]) -> pl.DataFrame:
    rows = [
        {"date": DAYS[i], "ticker": t, "score": float(t == order.get(i // 20, "UP"))}
        for i in range(21)
        for t in ["UP", "FLAT"]
    ]
    return pl.DataFrame(rows)


def test_return_is_net_of_the_entry_fee() -> None:
    result = simulate(scores({}), price_table(), "score", offset=0, top_k=1)

    # Two periods: 100% - 0.2% fee, then flat with no turnover.
    assert result.final == pytest.approx(1.998)


def test_drawdown_is_marked_daily_not_just_at_rebalances() -> None:
    result = simulate(scores({}), price_table(), "score", offset=0, top_k=1)

    # Day 10 marks 0.5 - 0.002, although both rebalance points are higher.
    assert result.max_drawdown == pytest.approx(0.498 - 1.0)


def test_switching_holdings_pays_turnover() -> None:
    result = simulate(scores({1: "FLAT"}), price_table(), "score", offset=0, top_k=1)

    assert result.final == pytest.approx(1.998 * (1.0 - 0.002))


def test_shuffling_keeps_each_days_labels() -> None:
    frame = pl.DataFrame(
        {"date": [DAYS[0]] * 5 + [DAYS[1]] * 5, "relevance": list(range(5)) * 2}
    ).with_columns(pl.col("relevance") + 10 * (pl.col("date") == DAYS[1]))

    mixed = shuffle_within_date(frame, seed=1)

    for day in DAYS[:2]:
        before = frame.filter(pl.col("date") == day)["relevance"].sort()
        after = mixed.filter(pl.col("date") == day)["relevance"].sort()
        assert after.to_list() == before.to_list()
    assert not np.array_equal(mixed["relevance"], frame["relevance"])


def outcome(ic=0.05, cagr=0.2, sharpe=1.0, drawdown=-0.2) -> dict:
    return {"ic": ic, "cagr": cagr, "sharpe": sharpe, "max_drawdown": drawdown}


@pytest.mark.parametrize(
    ("v2", "shuffled_p95", "expected"),
    [
        (outcome(0.06, 0.25, 1.2, -0.21), 0.03, True),
        (outcome(0.04, 0.25, 1.2), 0.03, False),  # IC below V1
        (outcome(0.06, 0.25, 1.2), 0.07, False),  # IC inside shuffled band
        (outcome(0.06, 0.19, 1.2), 0.03, False),  # CAGR below V1
        (outcome(0.06, 0.25, 0.9), 0.03, False),  # Sharpe below V1
        (outcome(0.06, 0.25, 1.2, -0.225), 0.03, False),  # 2.5 points deeper
    ],
)
def test_pass_rule(v2, shuffled_p95, expected) -> None:
    checks = evaluate_pass_rule(outcome(), v2, shuffled_p95)

    assert all(checks.values()) is expected


def test_each_date_gets_its_own_permutation() -> None:
    days = [day for day in DAYS[:20] for _ in range(8)]
    frame = pl.DataFrame({"date": days, "relevance": list(range(8)) * 20})

    mixed = shuffle_within_date(frame, seed=1)

    orders = {tuple(g["relevance"]) for _, g in mixed.group_by("date")}
    assert len(orders) > 15


def test_daily_equity_path_is_returned_with_its_dates() -> None:
    result = simulate(scores({}), price_table(), "score", offset=0, top_k=1)

    assert result.dates == DAYS
    assert len(result.curve) == len(result.dates)
    assert result.curve[0] == 1.0
    assert result.curve[-1] == pytest.approx(result.final)
