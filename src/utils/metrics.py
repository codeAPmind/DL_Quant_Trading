import numpy as np

class PerformanceAnalyzer:
    @staticmethod
    def compute_metrics(nav_series, benchmark_series=None, risk_free_rate=0.03):
        returns = nav_series.pct_change().dropna()
        years = max(len(returns) / 252, 1 / 252)
        total_return = nav_series.iloc[-1] / nav_series.iloc[0] - 1
        annual_return = (1 + total_return) ** (1 / years) - 1
        annual_vol = returns.std() * np.sqrt(252)
        sharpe = 0.0 if annual_vol == 0 else (annual_return - risk_free_rate) / annual_vol
        dd = (nav_series - nav_series.cummax()) / nav_series.cummax()
        max_dd = dd.min()
        calmar = np.inf if max_dd == 0 else annual_return / abs(max_dd)
        out = {"total_return": total_return, "annual_return": annual_return, "annual_volatility": annual_vol, "sharpe": sharpe, "max_drawdown": max_dd, "calmar": calmar}
        if benchmark_series is not None:
            bret = benchmark_series.pct_change().dropna()
            ret, bret = returns.align(bret, join="inner")
            ex = ret - bret
            te = ex.std() * np.sqrt(252)
            out["annual_excess"] = ex.mean() * 252
            out["information_ratio"] = 0.0 if te == 0 else out["annual_excess"] / te
        return out
