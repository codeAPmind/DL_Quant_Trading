import numpy as np

class PortfolioEnv:
    def __init__(self, config, stock_data, lstm_signals):
        self.config = config
        self.stock_data = stock_data
        self.lstm_signals = lstm_signals
        self.dates = sorted(stock_data.index.get_level_values(0).unique())
        self.n_stocks = config["n_stocks"]
        self.n_features = config["n_features"]
        self.current_step = 0
        self.holdings = np.zeros(self.n_stocks)
        self.portfolio_value = config["initial_cash"]

    def reset(self):
        self.current_step = 0
        self.holdings = np.zeros(self.n_stocks)
        self.portfolio_value = self.config["initial_cash"]
        return np.zeros(self.n_stocks * (self.n_features + 2) + 3), {}

    def step(self, action):
        w = np.maximum(action, 0)
        w = w / w.sum() if w.sum() > 0 else np.ones(self.n_stocks) / self.n_stocks
        turnover = np.abs(w - self.holdings).sum()
        ret = -turnover * self.config["commission"]
        self.portfolio_value *= (1 + ret)
        self.holdings = w
        self.current_step += 1
        done = self.current_step >= len(self.dates) - 1
        obs = np.zeros(self.n_stocks * (self.n_features + 2) + 3)
        return obs, float(ret), done, False, {"portfolio_value": self.portfolio_value}
