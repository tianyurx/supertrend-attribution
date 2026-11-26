# Supertrend: market exposure or timing?

A small, reproducible research-engineering case study by Tianyu Zhou: **does a fixed trend rule add value beyond simply holding less of the market?**

**Result:** in the 2021–2025 historical holdout, the fixed SPY Supertrend rule had a lower return than both buy-and-hold and the risk-calibrated control. Its descriptive timing component was negative. The implementation and unfavorable result are both included.

中文：这个案例展示因果时序、对照组、成本记账和诚实归因。它是公开的标准策略基线，不是我的私有选股、小时级策略或实盘系统。

![Holdout wealth and drawdown](results.png)

## Result at a glance

2021-01-04 open to 2025-12-31 open; 1,254 return intervals. All rows use adjusted SPY OHLC, zero-return cash and 5 bps per side, including entry, rebalancing and terminal liquidation.

| Method | CAGR | Annual volatility | Sharpe, cash = 0 | Max drawdown | Average exposure |
|---|---:|---:|---:|---:|---:|
| Supertrend 10/3 | 7.35% | 10.31% | 0.739 | −16.06% | 65.15% |
| Buy & hold | 14.47% | 17.27% | 0.869 | −26.29% | 100.00% |
| Risk matched on HIST | 8.01% | 9.40% | 0.867 | −14.86% | 54.42% |
| Exposure matched on HIST | 9.35% | 11.00% | 0.867 | −17.27% | 63.72% |

The strategy entered 23 long positions; its compounded total return was **42.33%**. Its smaller drawdown than full buy-and-hold comes with substantially less market exposure. It did not outperform the risk-calibrated control on return, Sharpe or drawdown in this holdout.

**Risk matched means calibrated on historical data, not forced to have identical realized holdout risk.** The controls use constant daily target weights estimated exclusively on 2005–2020. Their actual holdout volatilities are shown above. No holdout returns were used to choose those weights.

## What the attribution can and cannot say

Let `w` be the tradable position at an open and `r` the following open-to-open market return:

```text
sum(w * r) = mean(w) * sum(r) + sum((w - mean(w)) * r)
              participation          timing covariance
net arithmetic sum = participation + timing covariance - fee drag
```

For the holdout, the terms are **+48.73 − 8.48 − 2.30 = +37.95 percentage points**. This is the sum of daily returns, **not** the compounded 42.33% wealth gain, and not a causal breakdown of dollar profit. The full-window average exposure is used only for this descriptive identity, never to set a trading control.

Pearson correlation between the lagged binary signal and its tradable forward return is **−0.0131**: a small negative association. No statistical-significance or general alpha claim is made. In this sample, positive market participation explains the positive arithmetic result, while timing covariance and costs reduce it.

## Frozen design

[protocol.json](protocol.json) fixes the rules before return evaluation:

- One ETF, SPY; daily data from 2004 provides warm-up history. No stock selection, shorting or leverage.
- Wilder ATR length 10, multiplier 3, midpoint bands. The direction starts down until the initial ATR is available. Long in the up state, otherwise cash. These parameters were not searched.
- Signal uses the completed bar at close `t`; rebalance at open `t+1`; earn the return from open `t+1` to open `t+2`. Returns crossing a train/test boundary are excluded.
- Five expanding historical folds: 2016, 2017, 2018, 2019, 2020, with training beginning in 2005. Only control weights are calibrated; the indicator is fixed.
- One historical HOLD evaluation for 2021–2025. After that evaluation, no strategy, dataset or control was changed to improve its result.
- The primary cost is 5 bps one-way. Predeclared 0 and 10 bps sensitivities give strategy CAGRs of **7.85%, 7.35%, 6.86%**, respectively. They are sensitivity checks, not competing rules from which a winner was selected.
- Proportional fees use actual traded notional after price drift; the post-fee target is solved algebraically. Every evaluation window starts from cash and pays terminal liquidation fees.

Historical fold results for the same fixed rule:

| Test year | CAGR | Sharpe | Max drawdown | Pearson signal / forward-return correlation |
|---|---:|---:|---:|---:|
| 2016 | 7.37% | 0.930 | −7.07% | −0.0166 |
| 2017 | 13.95% | 2.423 | −3.61% | −0.0845 |
| 2018 | −8.17% | −0.824 | −13.88% | −0.0402 |
| 2019 | 19.26% | 2.096 | −5.78% | −0.0454 |
| 2020 | 9.59% | 0.636 | −14.54% | −0.0080 |

[results.json](results.json) contains every fold, all four controls, fixed weights, costs and exact holdout dates.

## Reproduce

Requires Python 3.12. The pinned environment was tested on macOS. Run from a fresh checkout:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python fetch_data.py
python run_study.py --hist-only
python run_study.py --evaluate-hold
```

`--evaluate-hold` refuses to run again once its local receipt exists. To verify an identical local rerun, use `python run_study.py --reproduce`; it checks code, protocol and data fingerprints and asserts that the saved numerical result is unchanged. It does not permit revised inputs under the original receipt.

The scripts write local daily ledgers to `local-results/`, including signal date, entry date, exit date, exposure, traded notional, gross/net return, equity and drawdown. Those ledgers are regenerated, not bundled market data.

## Validation and data provenance

**10 tests pass.** They check every prefix of a synthetic price path, future-price shocks, the Wilder ATR seed, next-open alignment, train/test boundary purging, exact self-financing round-trip costs, fractional allocations, initial drawdown, cash/full-market extremes and attribution reconciliation.

[provenance.json](provenance.json) records 5,535 downloaded rows, the vendor/library version, retrieval time, protocol hash and input SHA-256. The original normalized CSV hash is `61028c8ce8b1254c18796ab8ef3fa465a77e45a480ee99d9e02561dbf2c15ffd`.

Raw market data is not redistributed. Fetch it from Yahoo Finance using `yfinance` for your own permitted use. Provider revisions can change a fresh download, so exact numerical reproduction requires the same input hash. The method and dependency versions are reproducible even when the provider revises history. OHLC checks allow `1e-8` absolute rounding tolerance; observed adjustment noise was approximately `2.8e-14`. Prices were not repaired.

## Limits

This is **historical pseudo-out-of-sample**, not a preregistered prospective trial: the split was fixed before this computation, but the historical period was already observable. Adjusted OHLC is a return proxy and does not model exact dividend cash timing, taxes, auction fills, market impact or interest on idle cash. Zero cash yield can materially affect comparisons during high-rate years. The fees are a fixed assumption, not measured execution costs.

One ETF and 23 entries do not establish universality or statistical significance. The result is not an investment recommendation. No private signals, account positions, credentials or production code are included.

## Sources

- [TradingView: Supertrend calculation](https://www.tradingview.com/support/solutions/43000634738-supertrend/) — public recurrence; implementation here is independently written.
- [yfinance download documentation](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html) — adjusted OHLC and inclusive/exclusive date parameters.
