from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from src.features.technicals import FEATURE_COLS

FEATURES_PATH = Path("data/processed/technical_features.parquet")
MODEL_OUT_PATH = Path("data/processed/lgbm_ranker.txt")
RANK_COLS = [f"{col}_pct" for col in FEATURE_COLS]
EMBARGO_DAYS = 21


def prepare_cross_sectional_ranks(df: pl.DataFrame) -> pl.DataFrame:
    """Convert raw indicators into daily 0.0-1.0 cross-sectional percentiles."""
    rank_exprs = [
        ((pl.col(col).rank().over("date") - 1.0) / (pl.len().over("date") - 1.0))
        .fill_nan(0.5)
        .fill_null(0.5)
        .alias(f"{col}_pct")
        for col in FEATURE_COLS
    ]
    return df.with_columns(rank_exprs).sort(["date", "ticker"])


def add_quintile_labels(df: pl.DataFrame) -> pl.DataFrame:
    """Bucket 20d excess returns into 0 (worst) to 4 (best) per trading day."""
    return df.with_columns(
        (
            ((pl.col("target_excess_20d").rank(method="ordinal").over("date") - 1) * 5)
            // pl.len().over("date")
        )
        .cast(pl.Int32)
        .clip(0, 4)
        .alias("relevance")
    )


def _fit_ranker(
    train_df: pl.DataFrame, features: list[str] = RANK_COLS
) -> lgb.LGBMRanker:
    train_df = train_df.sort(["date", "ticker"])
    groups = train_df.group_by("date", maintain_order=True).len()["len"].to_list()

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=120,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        train_df.select(features).to_numpy(),
        train_df["relevance"].to_numpy(),
        group=groups,
    )
    return model


def _mean_daily_rank_ic(test_df: pl.DataFrame, preds: np.ndarray) -> float:
    scored = test_df.with_columns(pl.Series("score", preds))
    daily_ics: list[float] = []
    for _, grp in scored.group_by("date"):
        if len(grp) < 5:
            continue
        ic, _ = spearmanr(grp["score"].to_numpy(), grp["target_excess_20d"].to_numpy())
        if not np.isnan(ic):
            daily_ics.append(float(ic))
    return float(np.mean(daily_ics)) if daily_ics else 0.0


def run_walk_forward_and_scan() -> None:
    raw_feat = pl.read_parquet(FEATURES_PATH)
    df = prepare_cross_sectional_ranks(raw_feat)

    trainable = add_quintile_labels(df.drop_nulls(subset=["target_excess_20d"]))
    all_dates = trainable["date"].unique().sort().to_list()

    print("=== Walk-Forward Validation (21-Day Embargo Gap) ===")
    fold_ics: list[float] = []
    for test_year in [2022, 2023, 2024, 2025, 2026]:
        year_start = date(test_year, 1, 1)
        prior_dates = [d for d in all_dates if d < year_start]
        if len(prior_dates) <= EMBARGO_DAYS + 250:
            continue

        embargo_cutoff = prior_dates[-(EMBARGO_DAYS + 1)]
        train_fold = trainable.filter(pl.col("date") <= embargo_cutoff)
        test_fold = trainable.filter(pl.col("date").dt.year() == test_year)
        if test_fold.is_empty():
            continue

        model = _fit_ranker(train_fold)
        preds = model.predict(test_fold.select(RANK_COLS).to_numpy())
        ic = _mean_daily_rank_ic(test_fold, preds)
        fold_ics.append(ic)
        print(
            f"  Test {test_year} | Train <= {embargo_cutoff} "
            f"({len(train_fold):,} rows) | Out-of-Sample Rank IC: {ic:+.4f}"
        )

    print(f"  -> Overall Mean Rank IC: {np.mean(fold_ics):+.4f}\n")

    # Fit production model on all completed historical windows & scan latest day
    final_model = _fit_ranker(trainable)
    final_model.booster_.save_model(str(MODEL_OUT_PATH))

    latest_date = df["date"].max()
    live_df = df.filter(pl.col("date") == latest_date)
    live_scores = final_model.predict(live_df.select(RANK_COLS).to_numpy())

    ranked_today = (
        live_df.with_columns(pl.Series("ai_score", live_scores))
        .select(["date", "ticker", "adj_close", "ret_20d", "rsi_14", "ai_score"])
        .sort("ai_score", descending=True)
    )

    print(f"=== Live Stock Ranking Scan ({latest_date}) — Top 5 Candidates ===")
    print(ranked_today.head(5))
    print(f"\n=== Bottom 5 Laggards ({latest_date}) ===")
    print(ranked_today.tail(5))


if __name__ == "__main__":
    run_walk_forward_and_scan()
