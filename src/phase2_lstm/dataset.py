import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd

class TimeSeriesDataset(Dataset):
    def __init__(self, factor_df, label_series, seq_len=20):
        self.samples, self.labels = [], []
        for inst in factor_df.index.get_level_values(1).unique():
            x = factor_df.xs(inst, level=1)
            y = label_series.xs(inst, level=1)
            idx = x.index.intersection(y.index)
            if len(idx) <= seq_len:
                continue

            x_aligned = x.loc[idx].replace([np.inf, -np.inf], np.nan)
            # Keep sequence continuity: forward/backward fill then default 0.
            x_aligned = x_aligned.ffill().bfill().fillna(0.0)
            y_aligned = pd.Series(y.loc[idx]).replace([np.inf, -np.inf], np.nan)

            xv = x_aligned.to_numpy(dtype=np.float32, copy=False)
            yv = y_aligned.to_numpy(dtype=np.float32, copy=False)
            for i in range(seq_len, len(xv)):
                # Label at prediction timestamp must be valid.
                if not np.isfinite(yv[i]):
                    continue
                window = xv[i - seq_len : i]
                if not np.isfinite(window).all():
                    continue
                self.samples.append(window)
                self.labels.append(yv[i])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return torch.FloatTensor(self.samples[i]), torch.FloatTensor([self.labels[i]])

def create_dataloaders(factor_df, label_series, cfg):
    dates = factor_df.index.get_level_values(0)
    train_end = cfg["train_end"]
    valid_end = cfg["valid_end"]

    train_mask = dates <= train_end
    valid_mask = (dates > train_end) & (dates <= valid_end)
    test_mask = dates > valid_end

    datasets = {
        "train": TimeSeriesDataset(factor_df[train_mask], label_series[train_mask], cfg["seq_len"]),
        "valid": TimeSeriesDataset(factor_df[valid_mask], label_series[valid_mask], cfg["seq_len"]),
        "test": TimeSeriesDataset(factor_df[test_mask], label_series[test_mask], cfg["seq_len"]),
    }
    sizes = {k: len(v) for k, v in datasets.items()}
    print(
        f"[phase2] dataset sizes after cleaning: "
        f"train={sizes['train']} valid={sizes['valid']} test={sizes['test']}"
    )
    if sizes["train"] == 0:
        raise ValueError(
            "Phase2 train dataset is empty after cleaning. "
            "Check split periods, sequence length, and factor/label coverage."
        )
    if sizes["valid"] == 0 or sizes["test"] == 0:
        raise ValueError(
            "Phase2 valid/test dataset is empty after cleaning. "
            "Check split periods and date coverage in local qlib data."
        )
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=cfg["batch_size"], shuffle=True),
        "valid": DataLoader(datasets["valid"], batch_size=cfg["batch_size"], shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=cfg["batch_size"], shuffle=False),
    }
    return loaders
