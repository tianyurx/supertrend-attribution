"""Independent implementation of the published Supertrend recurrence.

Reference: https://www.tradingview.com/support/solutions/43000634738-supertrend/
No imports from private research projects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def supertrend(bars: pd.DataFrame, length: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """Row t uses high/low/close through t, with no future observations."""
    if length < 2 or multiplier <= 0:
        raise ValueError("Invalid indicator parameters")
    high, low, close = (bars[c].to_numpy(dtype=float) for c in ("High", "Low", "Close"))
    n = len(close)
    if not np.isfinite(np.column_stack([high, low, close])).all():
        raise ValueError("Nonfinite price")
    tr = high - low
    if n > 1:
        tr[1:] = np.maximum(tr[1:], np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    atr = np.full(n, np.nan)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    up = np.zeros(n, dtype=bool)
    if n >= length:
        atr[length - 1] = tr[:length].mean()
    for t in range(length - 1, n):
        if t >= length:
            atr[t] = ((length - 1) * atr[t - 1] + tr[t]) / length
        mid = (high[t] + low[t]) / 2
        raw_upper, raw_lower = mid + multiplier * atr[t], mid - multiplier * atr[t]
        if t == length - 1:
            upper[t], lower[t] = raw_upper, raw_lower
            continue
        upper[t] = raw_upper if raw_upper < upper[t - 1] or close[t - 1] > upper[t - 1] else upper[t - 1]
        lower[t] = raw_lower if raw_lower > lower[t - 1] or close[t - 1] < lower[t - 1] else lower[t - 1]
        up[t] = close[t] >= lower[t] if up[t - 1] else close[t] > upper[t]
    return pd.DataFrame({"atr": atr, "upper": upper, "lower": lower, "long_signal": up.astype(float)}, index=bars.index)


def execution_frame(bars: pd.DataFrame, signal: pd.Series) -> pd.DataFrame:
    """Index is execution bar j: signal j-1 earns Open[j+1]/Open[j]-1."""
    index_series = pd.Series(bars.index, index=bars.index)
    frame = pd.DataFrame({
        "signal_date": index_series.shift(1),
        "exit_date": index_series.shift(-1),
        "weight": signal.reindex(bars.index).shift(1),
        "market_return": bars["Open"].shift(-1) / bars["Open"] - 1,
    })
    return frame.dropna()


def simulate(frame: pd.DataFrame, weights: pd.Series, cost_bps: float) -> pd.DataFrame:
    """Self-financing daily rebalance; proportional costs, zero-return cash.

    At each open, risky value is marked before rebalancing. The fee is charged
    on actual traded notional, solving the target weight after the fee exactly.
    Every window starts from cash and liquidates at its final exit open.
    """
    if not len(frame):
        raise ValueError("Empty evaluation window")
    fee = cost_bps / 10_000
    if not 0 <= fee < 1:
        raise ValueError("Invalid transaction cost")
    w = weights.reindex(frame.index).to_numpy(float)
    returns = frame["market_return"].to_numpy(float)
    if not np.isfinite(w).all() or ((w < 0) | (w > 1)).any():
        raise ValueError("Weights must be finite and in [0,1]")
    records, pre_weight = [], 0.0
    for i, (target, ret) in enumerate(zip(w, returns)):
        if ret <= -1 or not np.isfinite(ret):
            raise ValueError("Invalid return")
        side = 1 if target >= pre_weight else -1
        post_fee = (1 + side * fee * pre_weight) / (1 + side * fee * target)
        turnover = abs(target * post_fee - pre_weight)
        gross = target * ret
        factor = post_fee * (1 + gross)
        end_weight = target * (1 + ret) / (1 + gross)
        if i == len(w) - 1:
            factor *= 1 - fee * end_weight
        records.append((target, pre_weight, turnover, gross, factor - 1))
        pre_weight = end_weight
    out = pd.DataFrame(records, index=frame.index, columns=["weight", "pre_weight", "turnover", "gross_return", "net_return"])
    out["equity"] = (1 + out["net_return"]).cumprod()
    out["drawdown"] = out["equity"] / out["equity"].cummax().clip(lower=1) - 1
    return out


def metrics(path: pd.DataFrame) -> dict:
    ret = path["net_return"]
    vol = float(ret.std(ddof=1) * np.sqrt(252))
    equity = float(path["equity"].iloc[-1])
    entries = int(((path["weight"] > 0) & (path["weight"].shift(1, fill_value=0) == 0)).sum())
    return {"observations": len(path), "total_return": equity - 1,
            "cagr": equity ** (252 / len(path)) - 1, "annual_volatility": vol,
            "sharpe_zero_cash": float(ret.mean() * 252 / vol) if vol else None,
            "max_drawdown": float(path["drawdown"].min()),
            "average_exposure": float(path["weight"].mean()), "entries": entries,
            "arithmetic_fee_drag": float((path["gross_return"] - ret).sum())}


def calibrate(hist: pd.DataFrame, cost_bps: float) -> dict:
    strategy = simulate(hist, hist["weight"], cost_bps)
    market = simulate(hist, pd.Series(1.0, index=hist.index), cost_bps)
    ratio = strategy["net_return"].std() / market["net_return"].std()
    return {"risk_weight": float(np.clip(ratio, 0, 1)), "exposure_weight": float(hist["weight"].mean()), "risk_ratio_unclipped": float(ratio)}


def compare(frame: pd.DataFrame, calibration: dict, cost_bps: float):
    weights = {"supertrend": frame["weight"], "buy_hold": pd.Series(1.0, index=frame.index),
               "hist_risk_matched": pd.Series(calibration["risk_weight"], index=frame.index),
               "hist_exposure_matched": pd.Series(calibration["exposure_weight"], index=frame.index)}
    paths = {name: simulate(frame, w, cost_bps) for name, w in weights.items()}
    return {name: metrics(path) for name, path in paths.items()}, paths


def attribution(frame: pd.DataFrame, path: pd.DataFrame) -> dict:
    w, r = frame["weight"], frame["market_return"]
    participation = float(w.mean() * r.sum())
    timing = float(((w - w.mean()) * r).sum())
    fees = float((path["gross_return"] - path["net_return"]).sum())
    reconstructed = participation + timing - fees
    observed = float(path["net_return"].sum())
    if not np.isclose(reconstructed, observed, atol=1e-12):
        raise AssertionError("Attribution does not reconcile")
    return {"market_participation_arithmetic": participation, "timing_covariance_arithmetic": timing,
            "fee_drag_arithmetic": fees, "net_arithmetic_sum": observed,
            "pearson_signal_forward_return": float(w.corr(r)) if w.nunique() > 1 else None,
            "interpretation": "Descriptive arithmetic identity, not causal alpha or compounded profit shares."}
