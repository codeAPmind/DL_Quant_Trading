from pathlib import Path

import pandas as pd
import qlib
import yaml
from qlib.data import D


def main():
    base_path = Path("config/base.yaml")
    p1_path = Path("config/phase1_lgbm.yaml")
    base_cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    p1_cfg = yaml.safe_load(p1_path.read_text(encoding="utf-8"))

    qlib.init(
        provider_uri=base_cfg["data"]["a_share"]["uri"],
        region=base_cfg["data"]["a_share"]["region"],
    )
    cal = D.calendar(start_time="2005-01-01", end_time="2030-12-31", freq="day")
    dates = [pd.Timestamp(d) for d in cal]
    n = len(dates)
    if n < 300:
        raise RuntimeError(f"Calendar too short: {n}")

    i_train = max(int(n * 0.7) - 1, 1)
    i_valid = max(int(n * 0.85) - 1, i_train + 1)

    train_period = [str(dates[0].date()), str(dates[i_train].date())]
    valid_period = [str(dates[i_train + 1].date()), str(dates[i_valid].date())]
    test_period = [str(dates[i_valid + 1].date()), str(dates[-1].date())]

    p1_cfg["data"]["train_period"] = train_period
    p1_cfg["data"]["valid_period"] = valid_period
    p1_cfg["data"]["test_period"] = test_period
    p1_path.write_text(yaml.safe_dump(p1_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print("Updated config/phase1_lgbm.yaml")
    print("train_period:", train_period)
    print("valid_period:", valid_period)
    print("test_period :", test_period)


if __name__ == "__main__":
    main()
