import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase2_lstm.dataset import create_dataloaders
from src.phase2_lstm.model import LSTMAlphaModel
from src.phase2_lstm.trainer import LSTMTrainer


def main():
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Phase2 needs torch. Run: pip install torch") from exc

    import qlib
    from qlib.contrib.data.handler import Alpha158
    from qlib.data.dataset import DatasetH

    base = yaml.safe_load(Path("config/base.yaml").read_text(encoding="utf-8"))
    p1 = yaml.safe_load(Path("config/phase1_lgbm.yaml").read_text(encoding="utf-8"))
    p2 = yaml.safe_load(Path("config/phase2_lstm.yaml").read_text(encoding="utf-8"))

    qlib.init(provider_uri=base["data"]["a_share"]["uri"], region=base["data"]["a_share"]["region"])

    # Reuse proven phase1 splits so phase2 always has valid data.
    train_period = p1["data"]["train_period"]
    valid_period = p1["data"]["valid_period"]
    test_period = p1["data"]["test_period"]

    handler = Alpha158(
        instruments=p2["data"]["instruments"],
        start_time=train_period[0],
        end_time=test_period[1],
        label=[p1["data"]["label"]["name"]],
    )
    dataset = DatasetH(
        handler=handler,
        segments={"train": train_period, "valid": valid_period, "test": test_period},
    )

    train = dataset.prepare("train", col_set=["feature", "label"])
    valid = dataset.prepare("valid", col_set=["feature", "label"])
    test = dataset.prepare("test", col_set=["feature", "label"])
    factor_df = pd.concat([train["feature"], valid["feature"], test["feature"]]).sort_index()
    label_series = pd.concat([train["label"], valid["label"], test["label"]]).iloc[:, 0].sort_index()

    dl_cfg = {
        "train_end": train_period[1],
        "valid_end": valid_period[1],
        "seq_len": p2["data"]["seq_len"],
        "batch_size": p2["data"]["batch_size"],
    }
    loaders = create_dataloaders(factor_df, label_series, dl_cfg)
    n_features = factor_df.shape[1]
    model = LSTMAlphaModel(
        n_features=n_features,
        hidden_size=p2["model"]["hidden_size"],
        num_layers=p2["model"]["num_layers"],
        dropout=p2["model"]["dropout"],
    )
    trainer = LSTMTrainer(model, p2)
    history = trainer.fit(loaders["train"], loaders["valid"])
    test_ic = trainer.evaluate(loaders["test"])

    Path("reports").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv("reports/phase2_train_history.csv", index=False)
    pd.DataFrame([{"test_ic": test_ic, "best_val_ic": trainer.best_ic, "n_features": n_features}]).to_csv(
        "reports/phase2_metrics.csv", index=False
    )
    print(f"Phase2 done. test_ic={test_ic:.5f}, best_val_ic={trainer.best_ic:.5f}, n_features={n_features}")


if __name__ == "__main__":
    main()
