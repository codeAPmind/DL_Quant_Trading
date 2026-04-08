import sys
import subprocess
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import BacktestEngine
from src.phase1_lgbm.model import LGBMAlphaModel
from src.phase1_lgbm.signal import build_diagnostics
from src.phase1_lgbm.strategy import TopKStrategy
from src.utils.metrics import PerformanceAnalyzer


def _has_qlib_day_data(data_root: Path) -> bool:
    return (data_root / "calendars" / "day.txt").exists() and (data_root / "instruments" / "all.txt").exists()


def _build_rebalance_signals(score_series: pd.Series, strategy: TopKStrategy, rebalance_freq: str):
    signals = {}
    current_holdings = []
    all_dates = sorted(pd.to_datetime(score_series.index.get_level_values(0)).unique())
    step_map = {"daily": 1, "weekly": 5, "biweekly": 10, "monthly": 20}
    step = step_map.get(str(rebalance_freq).lower(), 5)
    rebalance_dates = all_dates[::step]
    for dt in rebalance_dates:
        cs_scores = score_series.xs(dt, level=0)
        weights = strategy.generate_portfolio(cs_scores, current_holdings)
        signals[dt] = weights
        current_holdings = list(weights.keys())
    return signals, rebalance_dates


def _normalize_price_index(price: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(price.index, pd.MultiIndex):
        raise RuntimeError("Price index is not MultiIndex, cannot run backtest.")

    # Detect which level is date-like by parse success ratio.
    lvl0 = pd.Series(price.index.get_level_values(0))
    lvl1 = pd.Series(price.index.get_level_values(1))
    dt0 = pd.to_datetime(lvl0, errors="coerce")
    dt1 = pd.to_datetime(lvl1, errors="coerce")
    ratio0 = dt0.notna().mean()
    ratio1 = dt1.notna().mean()

    if ratio0 >= ratio1:
        date_level, stock_level, date_values = 0, 1, dt0
    else:
        date_level, stock_level, date_values = 1, 0, dt1

    if max(ratio0, ratio1) < 0.8:
        raise RuntimeError("Cannot detect date level from price index.")

    stock_values = price.index.get_level_values(stock_level).astype(str)
    normalized_index = pd.MultiIndex.from_arrays(
        [pd.DatetimeIndex(date_values), stock_values], names=["date", "stock"]
    )
    out = price.copy()
    out.index = normalized_index
    return out.sort_index()


def main():
    base_cfg = yaml.safe_load(Path("config/base.yaml").read_text(encoding="utf-8"))
    p1_cfg = yaml.safe_load(Path("config/phase1_lgbm.yaml").read_text(encoding="utf-8"))
    config = {
        "data": p1_cfg["data"],
        "model": p1_cfg["model"],
        "strategy": p1_cfg["strategy"],
        "backtest": base_cfg["backtest"],
    }

    import qlib
    from qlib.data import D

    provider_uri = base_cfg["data"]["a_share"]["uri"]
    data_root = Path(provider_uri).expanduser()
    if (not data_root.exists()) or (not _has_qlib_day_data(data_root)):
        print(f"[phase1] Qlib data missing/incomplete at: {data_root}")
        print("[phase1] Trying one-click bootstrap...")
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "bootstrap_qlib_data.py"),
            "--target-dir",
            str(data_root),
        ]
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
        if res.returncode != 0:
            raise RuntimeError(
                "Auto bootstrap failed.\n"
                "Option A (mirror retry): python scripts/bootstrap_qlib_data.py\n"
                "Option B (manual zip): python scripts/bootstrap_qlib_data.py --zip-path <local_zip>\n"
                "Option C (tushare build): python scripts/load_tushare_to_qlib.py --token <TUSHARE_TOKEN>"
            )
    qlib.init(provider_uri=provider_uri, region=base_cfg["data"]["a_share"]["region"])

    model = LGBMAlphaModel(config)
    dataset = model.prepare_data()
    model.train(dataset)
    selected_segment = "test"
    scores = model.predict_scores(dataset, segment=selected_segment)
    if scores.empty:
        print("[phase1] test segment is empty, fallback to valid segment.")
        selected_segment = "valid"
        scores = model.predict_scores(dataset, segment=selected_segment)
    if scores.empty:
        print("[phase1] valid segment is empty, fallback to train segment.")
        selected_segment = "train"
        scores = model.predict_scores(dataset, segment=selected_segment)
    if scores.empty:
        raise RuntimeError(
            "All segments are empty after feature/label filtering. "
            "Try narrowing date ranges in config/phase1_lgbm.yaml "
            "or re-download Qlib data."
        )

    strategy = TopKStrategy(config)
    signals, rebalance_dates = _build_rebalance_signals(
        scores, strategy, config["strategy"].get("rebalance_freq", "weekly")
    )

    score_dates = scores.index.get_level_values(0)
    test_start, test_end = str(score_dates.min().date()), str(score_dates.max().date())
    instruments = sorted(scores.index.get_level_values(1).unique().tolist())
    if not instruments:
        raise RuntimeError("No instruments found in score index.")
    price = D.features(
        instruments=instruments,
        fields=["$close", "$pre_close"],
        start_time=test_start,
        end_time=test_end,
    )
    if price is None or price.empty:
        raise RuntimeError(
            f"Price data is empty for range {test_start}~{test_end} and selected instruments. "
            "Please check Qlib data completeness."
        )
    price = _normalize_price_index(price)
    price = price.rename(columns={"$close": "close", "$pre_close": "pre_close"})

    engine = BacktestEngine(config["backtest"])
    price_dates = set(price.index.get_level_values("date").unique())
    signal_dates = set(pd.to_datetime(list(signals.keys())))
    overlap = len(price_dates & signal_dates)
    print(f"[phase1] signal_dates={len(signal_dates)} price_dates={len(price_dates)} overlap={overlap}")
    if overlap == 0:
        raise RuntimeError("No overlapping dates between signals and price data.")
    nav_df = engine.run(signals, price, rebalance_dates)
    if nav_df.empty:
        raise RuntimeError("Backtest returned empty nav dataframe.")
    nav_df["nav"] = nav_df["nav"].astype(float).ffill().bfill()
    if nav_df["nav"].isna().any():
        raise RuntimeError("NAV still contains NaN after fill, check pricing data.")
    metrics = PerformanceAnalyzer.compute_metrics(nav_df["nav"])
    label_df = dataset.prepare(selected_segment, col_set="label")
    labels = label_df.iloc[:, 0] if hasattr(label_df, "iloc") else pd.Series(dtype=float)
    diagnostics = build_diagnostics(scores, labels)

    Path("reports").mkdir(parents=True, exist_ok=True)
    nav_df.to_csv("reports/phase1_nav.csv")
    pd.Series(metrics).to_csv("reports/phase1_metrics.csv")
    diagnostics.to_csv("reports/phase1_signal_diagnostics.csv", index=False)
    print("Phase 1 done. Metrics:", metrics)
    print("Phase 1 signal diagnostics:", diagnostics.to_dict(orient="records"))


if __name__ == "__main__":
    main()
