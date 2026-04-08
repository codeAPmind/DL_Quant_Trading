import torch
from torch.utils.data import Dataset, DataLoader

class TimeSeriesDataset(Dataset):
    def __init__(self, factor_df, label_series, seq_len=20):
        self.samples, self.labels = [], []
        for inst in factor_df.index.get_level_values(1).unique():
            x = factor_df.xs(inst, level=1)
            y = label_series.xs(inst, level=1)
            idx = x.index.intersection(y.index)
            xv, yv = x.loc[idx].values, y.loc[idx].values
            for i in range(seq_len, len(xv)):
                self.samples.append(xv[i-seq_len:i])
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
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=cfg["batch_size"], shuffle=True),
        "valid": DataLoader(datasets["valid"], batch_size=cfg["batch_size"], shuffle=False),
        "test": DataLoader(datasets["test"], batch_size=cfg["batch_size"], shuffle=False),
    }
    return loaders
