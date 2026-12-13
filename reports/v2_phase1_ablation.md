# V2 Phase 1 ablation

Out-of-sample 2022-01-03 to 2026-11-12, 21-day embargo, top 5, 20-day hold, 20 bps turnover fee. Last year is partial.

## Verdict: V2 FAILS

Rule fixed before any V2 result:

- FAIL: mean IC beats V1
- FAIL: mean IC beats 95th percentile of shuffled runs
- FAIL: median CAGR beats V1
- FAIL: median Sharpe beats V1
- FAIL: median max drawdown within 2.0 points of V1

## Rank IC

| Model | 2022 | 2023 | 2024 | 2025 | 2026 | Mean |
|---|---|---|---|---|---|---|
| V1 (technicals) | +0.0029 | +0.0446 | +0.0558 | +0.0674 | -0.0602 | +0.0221 |
| V1 + fundamentals | -0.0776 | -0.0147 | +0.0972 | +0.0214 | -0.0390 | -0.0025 |
| V1 + regime | -0.0051 | +0.0163 | +0.0757 | +0.0730 | -0.0255 | +0.0269 |
| V2 (all) | -0.0456 | -0.0194 | +0.1039 | +0.0417 | -0.0422 | +0.0077 |
| Volatility only | -0.0107 | +0.1295 | +0.1383 | +0.1166 | -0.0282 | +0.0691 |

Shuffled labels (V2 features, 20 runs): mean IC from -0.0147 to +0.0293, median +0.0131, 95th percentile +0.0267.

## Portfolio: median [min, max] over 20 start days

| Portfolio | Net CAGR | Net Sharpe | Max drawdown (daily) |
|---|---|---|---|
| V1 (technicals) | 27.4% [13.9%, 35.0%] | 1.22 [0.65, 1.51] | -26.2% [-35.1%, -17.7%] |
| V1 + fundamentals | 17.5% [10.9%, 24.1%] | 0.80 [0.57, 1.10] | -32.8% [-42.8%, -22.2%] |
| V1 + regime | 25.7% [13.1%, 34.2%] | 1.08 [0.62, 1.48] | -26.9% [-36.1%, -23.5%] |
| V2 (all) | 21.9% [11.7%, 28.7%] | 0.99 [0.60, 1.26] | -34.8% [-41.5%, -24.3%] |
| Volatility only | 29.0% [22.7%, 35.8%] | 1.15 [0.97, 1.39] | -31.8% [-35.2%, -25.3%] |
| Equal weight, all 35 (no fees) | 17.8% [15.9%, 18.8%] | 1.34 [1.22, 1.49] | -16.1% [-16.3%, -15.9%] |
| SPY (no fees) | 11.4% [9.6%, 12.9%] | 0.80 [0.65, 0.91] | -22.2% [-24.5%, -22.1%] |

V1 reproduction check (start day 0): mean IC +0.0221, $10,000 grows to $23,495.08.

## Reading this

- The universe is 35 stocks chosen in hindsight, so all portfolio returns are flattered.
- 2026 had already been looked at before V2 was designed.
- Start days overlap heavily, so the range is not a confidence interval.
