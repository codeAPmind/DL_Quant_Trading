import pandas as pd

class BacktestEngine:
    def __init__(self, config):
        self.initial_cash = config["initial_cash"]
        self.commission = config["commission"]
        self.slippage = config["slippage"]

    def run(self, signals, price_data, rebalance_dates):
        cash, holdings, nav_history = self.initial_cash, {}, []
        for d in sorted(price_data.index.get_level_values(0).unique()):
            nav = cash + sum(holdings[s] * price_data.loc[(d, s), "close"] for s in holdings if (d, s) in price_data.index)
            nav_history.append({"date": d, "nav": nav})
            if d in rebalance_dates and d in signals:
                holdings, cash = self._rebalance(holdings, cash, nav, signals[d], price_data, d)
        return pd.DataFrame(nav_history).set_index("date")

    def _rebalance(self, holdings, cash, total, target, prices, d):
        for s in list(holdings.keys()):
            if s not in target and (d, s) in prices.index:
                px = prices.loc[(d, s), "close"]
                cash += holdings[s] * px * (1 - self.commission - self.slippage)
                del holdings[s]
        for s, w in target.items():
            if (d, s) not in prices.index or w <= 0:
                continue
            px = prices.loc[(d, s), "close"]
            cur = holdings.get(s, 0) * px
            tgt = total * w
            diff = tgt - cur
            if diff > 0:
                cost = diff * (1 + self.commission + self.slippage)
                if cost <= cash:
                    holdings[s] = holdings.get(s, 0) + diff / px
                    cash -= cost
        return holdings, cash
