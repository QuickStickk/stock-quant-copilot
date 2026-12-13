"""Walk-forward ablation of V1 (technicals) against V2 Phase 1.

The pass rule was fixed in the plan before any V2 result existed.

Run with: uv run python src/backtest/ablation.py
"""

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.simulator import (
    HOLDING_DAYS,
    ROUND_TRIP_COST_BPS,
    TOP_K,
    generate_oos_predictions,
)
from src.features.dataset import (
    DATASET_PATH,
    FUND_RANK_COLS,
    INTERACTIONS,
    MODEL_EXTRAS,
    PRICES_PATH,
    REGIME_COLS,
)
from src.features.technicals import BENCHMARK
from src.models.ranker import RANK_COLS, _mean_daily_rank_ic

REPORT_PATH = Path("reports/v2_phase1_ablation.md")
SHUFFLED_RUNS = 20
MAX_EXTRA_DRAWDOWN = 0.02
PERIODS_PER_YEAR = 252.0 / HOLDING_DAYS

VARIANTS = {
    "V1 (technicals)": RANK_COLS,
    "V1 + fundamentals": [*RANK_COLS, *FUND_RANK_COLS],
    "V1 + regime": [
        *RANK_COLS,
        *REGIME_COLS,
        *[n for n, (_, rank) in INTERACTIONS.items() if "earnings" not in rank],
    ],
    "V2 (all)": [*RANK_COLS, *MODEL_EXTRAS],
}


@dataclass
class Result:
    cagr: float
    sharpe: float
    max_drawdown: float
    final: float
    dates: list[date]  # one per point of `curve`
    curve: np.ndarray  # daily equity, starting at 1.0


def simulate(
    oos: pl.DataFrame,
    prices: pl.DataFrame,
    score: str | None,
    offset: int,
    top_k: int = TOP_K,
    fee: bool = True,
) -> Result:
    """Rebalance every 20 days from `offset`; equity is marked every day.

    `prices` has one row per trading day and one adjusted-price column per
    ticker. `score=None` holds every ticker in `oos` on that date.
    """
    calendar = prices["date"].to_list()
    position = {day: i for i, day in enumerate(calendar)}
    equity, path, returns, held = 1.0, [1.0], [], set()
    rebalances = oos["date"].unique().sort().to_list()[offset::HOLDING_DAYS]

    for day in rebalances:
        candidates = oos.filter(pl.col("date") == day)
        if score is not None:
            candidates = candidates.sort(score, descending=True).head(top_k)
        picks = candidates["ticker"].to_list()
        start = position[day]
        window = prices.slice(start, HOLDING_DAYS + 1).select(picks).to_numpy()
        relative = (window[1:] / window[0]).mean(axis=1)

        turnover = 1.0 if not held else len(set(picks) - held) / len(picks)
        cost = turnover * ROUND_TRIP_COST_BPS / 10_000.0 if fee else 0.0
        path.extend(equity * (relative - cost))
        period_return = float(relative[-1]) - 1.0 - cost
        returns.append(period_return)
        equity *= 1.0 + period_return
        held = set(picks)

    r = np.array(returns)
    curve = np.array(path)
    first = position[rebalances[0]]
    return Result(
        cagr=equity ** (PERIODS_PER_YEAR / len(r)) - 1.0,
        sharpe=float(r.mean() / (r.std() + 1e-8) * math.sqrt(PERIODS_PER_YEAR)),
        max_drawdown=float(np.min(curve / np.maximum.accumulate(curve) - 1.0)),
        final=equity,
        dates=calendar[first : first + len(curve)],
        curve=curve,
    )


def shuffle_within_date(df: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Permute training labels among the stocks of each date, independently."""
    rng = np.random.default_rng(seed)
    labels = df["relevance"].to_numpy().copy()
    rows = df.with_row_index("row").group_by("date", maintain_order=True).agg("row")
    for index in rows["row"]:
        index = index.to_numpy()
        labels[index] = rng.permutation(labels[index])
    return df.with_columns(pl.Series("relevance", labels, dtype=df["relevance"].dtype))


def evaluate_pass_rule(v1: dict, v2: dict, shuffled_p95: float) -> dict[str, bool]:
    sharpe_wins = v2["sharpe"] > v1["sharpe"]
    return {
        "mean IC beats V1": v2["ic"] > v1["ic"],
        "mean IC beats 95th percentile of shuffled runs": v2["ic"] > shuffled_p95,
        "median CAGR beats V1": v2["cagr"] > v1["cagr"],
        "median Sharpe beats V1": sharpe_wins,
        "median max drawdown within 2.0 points of V1": sharpe_wins
        and v2["max_drawdown"] >= v1["max_drawdown"] - MAX_EXTRA_DRAWDOWN,
    }


def yearly_ic(oos: pl.DataFrame, score: str) -> dict[int, float]:
    years = sorted(oos["date"].dt.year().unique().to_list())
    out = {}
    for year in years:
        fold = oos.filter(pl.col("date").dt.year() == year)
        out[year] = _mean_daily_rank_ic(fold, fold[score].to_numpy())
    return out


def across_offsets(oos, prices, score, fee=True) -> list[Result]:
    return [
        simulate(oos, prices, score, offset, fee=fee) for offset in range(HOLDING_DAYS)
    ]


def _spread(results: list[Result], field: str, percent: bool) -> str:
    values = [getattr(r, field) for r in results]
    low, mid, high = min(values), float(np.median(values)), max(values)
    if percent:
        return f"{mid:.1%} [{low:.1%}, {high:.1%}]"
    return f"{mid:.2f} [{low:.2f}, {high:.2f}]"


def _medians(ic: float, results: list[Result]) -> dict:
    return {
        "ic": ic,
        **{
            f: float(np.median([getattr(r, f) for r in results]))
            for f in ["cagr", "sharpe", "max_drawdown"]
        },
    }


@dataclass
class Ablation:
    ics: dict[str, dict[int, float]]  # model -> year -> mean rank IC
    books: dict[str, list[Result]]  # portfolio -> one result per start day
    shuffled: list[float]  # mean IC of each shuffled-label run
    checks: dict[str, bool]
    span: str

    @property
    def mean_ic(self) -> dict[str, float]:
        return {name: float(np.mean(list(v.values()))) for name, v in self.ics.items()}

    @property
    def p95(self) -> float:
        return float(np.percentile(self.shuffled, 95))


def compute_ablation() -> Ablation:
    data = pl.read_parquet(DATASET_PATH)
    raw = pl.read_parquet(PRICES_PATH)
    prices = raw.pivot(on="ticker", index="date", values="adj_close").sort("date")

    ics: dict[str, dict[int, float]] = {}
    books: dict[str, list[Result]] = {}
    for name, features in VARIANTS.items():
        print(f"Walk-forward: {name}...")
        oos = generate_oos_predictions(data, features)
        ics[name] = yearly_ic(oos, "ai_score")
        books[name] = across_offsets(oos, prices, "ai_score")

    print("Baselines...")
    ics["Volatility only"] = yearly_ic(oos, "volatility_20d_pct")
    books["Volatility only"] = across_offsets(oos, prices, "volatility_20d_pct")
    books["Equal weight, all 35 (no fees)"] = across_offsets(
        oos, prices, None, fee=False
    )
    spy = oos.select("date").unique().with_columns(ticker=pl.lit(BENCHMARK))
    books["SPY (no fees)"] = across_offsets(spy, prices, None, fee=False)

    shuffled = []
    for seed in range(SHUFFLED_RUNS):
        print(f"Shuffled labels {seed + 1}/{SHUFFLED_RUNS}...")
        noise = generate_oos_predictions(
            data,
            VARIANTS["V2 (all)"],
            relabel=lambda fold, s=seed: shuffle_within_date(fold, s),
        )
        shuffled.append(float(np.mean(list(yearly_ic(noise, "ai_score").values()))))
    p95 = float(np.percentile(shuffled, 95))

    mean_ic = {name: float(np.mean(list(v.values()))) for name, v in ics.items()}
    checks = evaluate_pass_rule(
        _medians(mean_ic["V1 (technicals)"], books["V1 (technicals)"]),
        _medians(mean_ic["V2 (all)"], books["V2 (all)"]),
        p95,
    )
    return Ablation(ics, books, shuffled, checks, data_span(oos))


def render_report(result: Ablation) -> str:
    ics, books, shuffled = result.ics, result.books, result.shuffled
    checks, mean_ic, p95 = result.checks, result.mean_ic, result.p95
    years = sorted(next(iter(ics.values())))
    first = books["V1 (technicals)"][0]
    lines = [
        "# V2 Phase 1 ablation",
        "",
        (
            f"Out-of-sample {result.span}, 21-day embargo, top {TOP_K}, "
            f"{HOLDING_DAYS}-day hold, {ROUND_TRIP_COST_BPS:.0f} bps turnover fee. "
            "Last year is partial."
        ),
        "",
        f"## Verdict: V2 {'PASSES' if all(checks.values()) else 'FAILS'}",
        "",
        "Rule fixed before any V2 result:",
        "",
        *[f"- {'PASS' if ok else 'FAIL'}: {text}" for text, ok in checks.items()],
        "",
        "## Rank IC",
        "",
        "| Model | " + " | ".join(str(y) for y in years) + " | Mean |",
        "|---" * (len(years) + 2) + "|",
    ]
    for name, by_year in ics.items():
        cells = " | ".join(f"{by_year[y]:+.4f}" for y in years)
        lines.append(f"| {name} | {cells} | {mean_ic[name]:+.4f} |")
    lines += [
        "",
        (
            f"Shuffled labels (V2 features, {SHUFFLED_RUNS} runs): mean IC from "
            f"{min(shuffled):+.4f} to {max(shuffled):+.4f}, median "
            f"{np.median(shuffled):+.4f}, 95th percentile {p95:+.4f}."
        ),
        "",
        f"## Portfolio: median [min, max] over {HOLDING_DAYS} start days",
        "",
        "| Portfolio | Net CAGR | Net Sharpe | Max drawdown (daily) |",
        "|---|---|---|---|",
    ]
    for name, results in books.items():
        lines.append(
            f"| {name} | {_spread(results, 'cagr', True)} "
            f"| {_spread(results, 'sharpe', False)} "
            f"| {_spread(results, 'max_drawdown', True)} |"
        )
    lines += [
        "",
        (
            f"V1 reproduction check (start day 0): mean IC "
            f"{mean_ic['V1 (technicals)']:+.4f}, $10,000 grows to "
            f"${10_000 * first.final:,.2f}."
        ),
        "",
        "## Reading this",
        "",
        (
            "- The universe is 35 stocks chosen in hindsight, so all portfolio "
            "returns are flattered."
        ),
        "- 2026 had already been looked at before V2 was designed.",
        "- Start days overlap heavily, so the range is not a confidence interval.",
        "",
    ]
    return "\n".join(lines)


def run_ablation() -> Path:
    report = render_report(compute_ablation())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    return REPORT_PATH


def data_span(oos: pl.DataFrame) -> str:
    first: date = oos["date"].min()
    last: date = oos["date"].max()
    return f"{first} to {last}"


if __name__ == "__main__":
    run_ablation()
