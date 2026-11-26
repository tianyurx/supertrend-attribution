import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest
from strategy import supertrend, execution_frame, simulate, attribution


def sample(n=140):
    rng = np.random.default_rng(19)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .018, n)))
    return pd.DataFrame({"Open": close * .999, "High": close * 1.012,
                         "Low": close * .985, "Close": close}, index=pd.bdate_range("2010-01-01", periods=n))


def test_prefix_invariance_every_bar():
    bars = sample()
    full = supertrend(bars)
    for t in range(len(bars)):
        assert_frame_equal(full.iloc[:t + 1], supertrend(bars.iloc[:t + 1]))


def test_future_price_shock_cannot_change_past_signal():
    bars = sample()
    changed = bars.copy()
    changed.iloc[80:] *= 7
    assert_frame_equal(supertrend(bars).iloc[:80], supertrend(changed).iloc[:80])


def test_wilder_seed_and_recursion():
    bars = pd.DataFrame({"High": [11., 13., 14., 17.], "Low": [9., 10., 11., 12.], "Close": [10., 12., 13., 16.]})
    actual = supertrend(bars, length=3)
    assert np.isnan(actual.atr.iloc[1])
    assert actual.atr.iloc[2] == pytest.approx((2 + 3 + 3) / 3)
    assert actual.atr.iloc[3] == pytest.approx((((2 + 3 + 3) / 3) * 2 + 5) / 3)


def test_signal_executes_next_open_and_never_at_signal_close():
    bars = sample(4)
    bars["Open"] = [100., 110., 121., 133.1]
    signal = pd.Series([1., 0., 1., 0.], index=bars.index)
    f = execution_frame(bars, signal)
    assert f.index.tolist() == bars.index[1:3].tolist()
    assert f.signal_date.iloc[0] == bars.index[0]
    assert f.exit_date.iloc[0] == bars.index[2]
    assert f.weight.tolist() == [1., 0.]
    assert f.market_return.to_numpy() == pytest.approx([.1, .1])


def test_self_financing_round_trip_cost_and_initial_drawdown():
    f = pd.DataFrame({"market_return": [.1]}, index=[0])
    p = simulate(f, pd.Series([1.]), 100)
    assert p.equity.iloc[-1] == pytest.approx(1 / 1.01 * 1.1 * .99)
    negative = simulate(pd.DataFrame({"market_return": [-.1]}), pd.Series([1.]), 0)
    assert negative.drawdown.iloc[0] == pytest.approx(-.1)


def test_cash_and_full_market_extremes():
    f = pd.DataFrame({"market_return": [.1, -.1, .05]})
    assert simulate(f, pd.Series([0., 0., 0.]), 10).equity.iloc[-1] == 1
    assert simulate(f, pd.Series([1., 1., 1.]), 0).equity.iloc[-1] == pytest.approx(1.1 * .9 * 1.05)


def test_attribution_is_exact_but_not_compounded():
    f = pd.DataFrame({"weight": [1., 0., 1., 0.], "market_return": [.1, -.05, -.02, .03]})
    p = simulate(f, f.weight, 5)
    a = attribution(f, p)
    assert a["market_participation_arithmetic"] == pytest.approx(.03)
    assert a["timing_covariance_arithmetic"] == pytest.approx(.05)
    assert a["net_arithmetic_sum"] == pytest.approx(p.net_return.sum())


def test_invalid_leverage_is_rejected():
    with pytest.raises(ValueError):
        simulate(pd.DataFrame({"market_return": [.01]}), pd.Series([1.1]), 5)


def test_fractional_target_pays_actual_notional_fee():
    f = pd.DataFrame({"market_return": [0.]})
    p = simulate(f, pd.Series([.5]), 100)
    assert p.turnover.iloc[0] == pytest.approx(.5 / 1.005)
    assert p.equity.iloc[-1] == pytest.approx((1 / 1.005) * .995)


def test_period_split_purges_cross_boundary_return():
    from run_study import split_window
    dates = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04"])
    f = pd.DataFrame({"exit_date": pd.to_datetime(["2020-12-31", "2021-01-04", "2021-01-05"]),
                      "market_return": [.01, .99, .02]}, index=dates)
    hist = split_window(f, "2005-01-01", "2020-12-31")
    assert hist.index.tolist() == [dates[0]]
