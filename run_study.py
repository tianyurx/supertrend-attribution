"""Fixed-rule study. Run --hist-only, then --evaluate-hold once after tests pass."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from strategy import supertrend, execution_frame, calibrate, compare, attribution

BASE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    return {p.name: digest(p) for p in sorted(BASE.glob("*.py"))} | {
        "protocol.json": digest(BASE / "protocol.json"), "data/SPY.csv": digest(BASE / "data/SPY.csv")}


def load():
    cfg = json.loads((BASE / "protocol.json").read_text())
    bars = pd.read_csv(BASE / "data/SPY.csv", index_col="Date", parse_dates=True)
    provenance = json.loads((BASE / "provenance.json").read_text())
    if provenance["sha256"] != digest(BASE / "data/SPY.csv"):
        raise RuntimeError("Data hash mismatch")
    if provenance["protocol_sha256"] != digest(BASE / "protocol.json"):
        raise RuntimeError("Protocol changed after data collection")
    if bars.index.has_duplicates or not bars.index.is_monotonic_increasing:
        raise RuntimeError("Data index must be unique and chronological")
    signal = supertrend(bars, cfg["atr_length"], cfg["atr_multiplier"])["long_signal"]
    frame = execution_frame(bars, signal)
    if not ((frame.signal_date < frame.index) & (frame.index < frame.exit_date)).all():
        raise AssertionError("Execution chronology violated")
    return cfg, frame, provenance


def split_window(frame, start, end):
    """Include only returns whose execution AND exit lie within the window."""
    return frame[(frame.index >= pd.Timestamp(start)) & (frame.exit_date <= pd.Timestamp(end))]


def historical(cfg, frame):
    rows = []
    for year in cfg["walk_forward_years"]:
        cutoff = pd.Timestamp(f"{year}-01-01")
        train = frame[(frame.index >= pd.Timestamp(cfg["hist_start"])) & (frame.exit_date < cutoff)]
        test = split_window(frame, cutoff, f"{year}-12-31")
        scale = calibrate(train, cfg["primary_one_way_cost_bps"])
        results, paths = compare(test, scale, cfg["primary_one_way_cost_bps"])
        rows.append({"year": year, "train_last_exit": str(train.exit_date.iloc[-1].date()),
                     "test_first_entry": str(test.index[0].date()), "calibration": scale,
                     "metrics": results, "attribution": attribution(test, paths["supertrend"])})
    return rows


def render(paths):
    colors = {"supertrend": "#008577", "buy_hold": "#3864be", "hist_risk_matched": "#d38b20", "hist_exposure_matched": "#945caa"}
    names = {"supertrend": "Supertrend 10/3", "buy_hold": "Buy & hold", "hist_risk_matched": "Risk matched on HIST", "hist_exposure_matched": "Exposure matched on HIST"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for name, path in paths.items():
        axes[0].plot(path.index, path.equity, label=names[name], color=colors[name], lw=1.5)
        axes[1].plot(path.index, path.drawdown * 100, color=colors[name], lw=1.3)
    axes[0].set_ylabel("Wealth (initial = 1, log scale)")
    axes[0].set_yscale("log")
    axes[0].legend(loc="upper left", frameon=False, ncol=2)
    axes[1].set_ylabel("Drawdown (%)")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle("SPY: trend timing versus market participation", fontsize=16, fontweight="bold", y=.98)
    axes[0].set_title("Historical HOLD 2021–2025 · next-open execution · 5 bps one-way · no leverage", fontsize=10, pad=12)
    fig.text(.09, .025, "Risk/exposure weights calibrated on 2005–2020 only. Adjusted OHLC proxy; zero-return cash.\nHistorical pseudo-OOS, not a prospective test. Realized HOLD risk may differ.", fontsize=9, color="#555555")
    fig.subplots_adjust(top=.87, bottom=.14, hspace=.1, left=.09, right=.97)
    fig.savefig(BASE / "results.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--hist-only", action="store_true")
    modes.add_argument("--evaluate-hold", action="store_true")
    modes.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    cfg, frame, provenance = load()
    local = BASE / "local-results"
    local.mkdir(exist_ok=True)
    receipt = local / "hold-receipt.json"
    current = fingerprint()
    if args.evaluate_hold and receipt.exists():
        raise SystemExit("HOLD already consumed. Use --reproduce only with identical code, protocol and data.")
    if args.reproduce:
        if not receipt.exists() or json.loads(receipt.read_text())["fingerprints"] != current:
            raise SystemExit("Reproduction requires the original unchanged local receipt and fingerprints.")
    hist_rows = historical(cfg, frame)
    if args.hist_only:
        (local / "hist.json").write_text(json.dumps(hist_rows, indent=2) + "\n")
        print(json.dumps({"walk_forward_folds": len(hist_rows), "HOLD_evaluated": False,
                          "hist_last_test_year": hist_rows[-1]["year"]}, indent=2))
        return
    hist = frame[(frame.index >= pd.Timestamp(cfg["hist_start"])) & (frame.exit_date < pd.Timestamp(cfg["hold_start"]))]
    hold = split_window(frame, cfg["hold_start"], cfg["hold_end"])
    scale = calibrate(hist, cfg["primary_one_way_cost_bps"])
    summaries, paths = compare(hold, scale, cfg["primary_one_way_cost_bps"])
    attribution_result = attribution(hold, paths["supertrend"])
    sensitivities = {str(cost): compare(hold, scale, cost)[0] for cost in cfg["sensitivity_cost_bps"]}
    result = {"study": cfg["study"], "protocol_sha256": digest(BASE / "protocol.json"),
              "data_sha256": provenance["sha256"], "walk_forward_hist": hist_rows,
              "calibration": scale, "hold": {"first_signal": str(hold.signal_date.iloc[0].date()),
              "first_entry": str(hold.index[0].date()), "last_exit": str(hold.exit_date.iloc[-1].date()),
              "metrics": summaries, "attribution": attribution_result, "predeclared_cost_sensitivity_bps": sensitivities}}
    if args.reproduce:
        if result != json.loads((BASE / "results.json").read_text()):
            raise AssertionError("Reproduction differs from the original result")
        print("Identical code, data and protocol reproduced the saved result.")
        return
    receipt.write_text(json.dumps({"evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "fingerprints": current}, indent=2) + "\n")
    (BASE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, path in paths.items():
        hold.join(path.drop(columns=["weight"])).to_csv(local / f"{name}-ledger.csv", index_label="entry_date", float_format="%.12g")
    render(paths)
    print(json.dumps({"hold": result["hold"], "calibration": scale}, indent=2))


if __name__ == "__main__":
    main()
