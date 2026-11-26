"""Download public adjusted OHLC locally; never commit the vendor dataset."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import yfinance as yf

BASE = Path(__file__).resolve().parent


def main():
    cfg = json.loads((BASE / "protocol.json").read_text())
    dest = BASE / "data" / "SPY.csv"
    if dest.exists():
        raise SystemExit("Frozen data already exists. Reuse it; do not silently refresh a published study.")
    data = yf.download(cfg["ticker"], start=cfg["download_start"], end=cfg["download_end_exclusive"],
                       interval="1d", auto_adjust=True, back_adjust=False, repair=False,
                       actions=False, progress=False, threads=False, multi_level_index=False)
    if data is None or len(data) < 5000:
        raise RuntimeError("Insufficient downloaded history")
    data = data[["Open", "High", "Low", "Close", "Volume"]]
    data.index = data.index.tz_localize(None)
    if data.index.has_duplicates or not data.index.is_monotonic_increasing:
        raise RuntimeError("Invalid chronological index")
    if not np.isfinite(data.to_numpy()).all() or (data[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise RuntimeError("Invalid values")
    # Multiplication during OHLC adjustment can differ by machine epsilon.
    tolerance = 1e-8
    if ((data["High"] + tolerance < data[["Open", "Close", "Low"]].max(axis=1)) | (data["Low"] - tolerance > data[["Open", "Close", "High"]].min(axis=1))).any():
        raise RuntimeError("OHLC bounds failed")
    dest.parent.mkdir(exist_ok=True)
    data.to_csv(dest, index_label="Date", float_format="%.10f")
    provenance = {"provider": "Yahoo Finance via yfinance", "yfinance_version": yf.__version__,
                  "fetched_at_utc": datetime.now(timezone.utc).isoformat(), "auto_adjust": True,
                  "repair": False, "ohlc_bounds_absolute_tolerance": tolerance, "rows": len(data), "first_date": str(data.index[0].date()),
                  "last_date": str(data.index[-1].date()), "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                  "data_redistributed": False, "protocol_sha256": hashlib.sha256((BASE / "protocol.json").read_bytes()).hexdigest()}
    (BASE / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
