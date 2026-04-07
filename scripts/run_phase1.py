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
from src.phase1_lgbm.strategy import TopKStrategy
from src.utils.metrics import PerformanceAnalyzer


def _has_qlib_day_data(data_root: Path) -> bool:
    return (data_root / "calendars" / "day.txt").exists() and (data_root / "instruments" / "all.txt").exists()


def _build_weekly_signals(score_series: pd.Series, strategy: TopKStrategy):
    signals = {}
    current_holdings = []
    all_dates = sorted(score_series.index.get_level_values(0).unique())
    rebalance_dates = all_dates[::5]
    for dt in rebalance_dates:
        cs_scores = score_series.xs(dt, level=0)
        weights = strategy.generate_portfolio(cs_scores, current_holdings)
        signals[dt] = weights
        current_holdings = list(weights.keys())
    return signals, rebalance_dates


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
    scores = model.predict_scores(dataset, segment="test")
    if scores.empty:
        print("[phase1] test segment is empty, fallback to valid segment.")
        scores = model.predict_scores(dataset, segment="valid")
    if scores.empty:
        print("[phase1] valid segment is empty, fallback to train segment.")
        scores = model.predict_scores(dataset, segment="train")
    if scores.empty:
        raise RuntimeError(
            "All segments are empty after feature/label filtering. "
            "Try narrowing date ranges in config/phase1_lgbm.yaml "
            "or re-download Qlib data."
        )

    strategy = TopKStrategy(config)
    signals, rebalance_dates = _build_weekly_signals(scores, strategy)

    test_start, test_end = config["data"]["test_period"]
    price = D.features(
        instruments=config["data"]["instruments"],
        fields=["$close", "$pre_close"],
        start_time=test_start,
        end_time=test_end,
    )
    price = price.rename(columns={"$close": "close", "$pre_close": "pre_close"})

    engine = BacktestEngine(config["backtest"])
    nav_df = engine.run(signals, price, rebalance_dates)
    metrics = PerformanceAnalyzer.compute_metrics(nav_df["nav"])

    Path("reports").mkdir(parents=True, exist_ok=True)
    nav_df.to_csv("reports/phase1_nav.csv")
    pd.Series(metrics).to_csv("reports/phase1_metrics.csv")
    print("Phase 1 done. Metrics:", metrics)


if __name__ == "__main__":
    main()
