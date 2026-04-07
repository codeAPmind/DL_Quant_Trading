import numpy as np
import pandas as pd
from src.phase3_rl.env import PortfolioEnv

def test_env_step_shapes():
    dates, stocks = ["2024-01-01", "2024-01-02", "2024-01-03"], ["A", "B", "C"]
    idx = pd.MultiIndex.from_product([dates, stocks], names=["date", "stock"])
    data = pd.DataFrame(np.random.randn(len(idx), 3), index=idx, columns=["f1", "f2", "f3"])
    sig = pd.DataFrame(np.random.randn(len(dates), len(stocks)), index=dates, columns=stocks)
    env = PortfolioEnv({"n_stocks": 3, "n_features": 2, "initial_cash": 1000, "commission": 0.001}, data, sig)
    obs, _ = env.reset()
    assert obs.shape[0] == 3 * 4 + 3
