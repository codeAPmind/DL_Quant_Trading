import pandas as pd

class BacktestEngine:
    def __init__(self, config):
        self.initial_cash = config["initial_cash"]
        self.commission = config["commission"]
        self.slippage = config["slippage"]

    def run(self, signals, price_data, rebalance_dates):
        if price_data is None or price_data.empty:
            return pd.DataFrame(columns=["nav"], index=pd.Index([], name="date"))
        cash, holdings, nav_history = self.initial_cash, {}, []
        last_price = {}
        for d in sorted(price_data.index.get_level_values(0).unique()):
            nav = cash
            for s, shares in holdings.items():
                if (d, s) in price_data.index:
                    px = price_data.loc[(d, s), "close"]
                    if pd.notna(px):
                        last_price[s] = float(px)
                if s in last_price:
                    nav += shares * last_price[s]
            nav_history.append({"date": d, "nav": nav})
            if d in rebalance_dates and d in signals:
                holdings, cash, last_price = self._rebalance(holdings, cash, nav, signals[d], price_data, d, last_price)
        if not nav_history:
            return pd.DataFrame(columns=["nav"], index=pd.Index([], name="date"))
        return pd.DataFrame(nav_history).set_index("date")

    def _rebalance(self, holdings, cash, total, target, prices, d, last_price):
        for s in list(holdings.keys()):
            if s not in target and (d, s) in prices.index:
                px = prices.loc[(d, s), "close"]
                if pd.notna(px):
                    last_price[s] = float(px)
            if s not in target and s in last_price:
                cash += holdings[s] * last_price[s] * (1 - self.commission - self.slippage)
                del holdings[s]
        for s, w in target.items():
            if w <= 0:
                continue
            if (d, s) in prices.index:
                px = prices.loc[(d, s), "close"]
                if pd.notna(px):
                    last_price[s] = float(px)
            if s not in last_price:
                continue
            px = last_price[s]
            cur = holdings.get(s, 0) * px
            tgt = total * w
            diff = tgt - cur
            if diff > 0:
                cost = diff * (1 + self.commission + self.slippage)
                if cost <= cash:
                    holdings[s] = holdings.get(s, 0) + diff / px
                    cash -= cost
            else:
                # Support partial sell to move toward target.
                sell_amount = min(-diff, cur)
                if sell_amount > 0:
                    holdings[s] = max(0.0, holdings.get(s, 0) - sell_amount / px)
                    cash += sell_amount * (1 - self.commission - self.slippage)
        return holdings, cash, last_price
