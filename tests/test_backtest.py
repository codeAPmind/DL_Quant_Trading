import pandas as pd
from src.backtest.engine import BacktestEngine

def test_backtest_runs():
    idx = pd.MultiIndex.from_product([["2024-01-01", "2024-01-02"], ["A", "B"]], names=["date", "stock"])
    price = pd.DataFrame({"close": [10, 20, 11, 19]}, index=idx)
    signals = {"2024-01-01": {"A": 0.5, "B": 0.5}}
    nav = BacktestEngine({"initial_cash": 100000, "commission": 0.001, "slippage": 0.001}).run(signals, price, ["2024-01-01"])
    assert len(nav) == 2
