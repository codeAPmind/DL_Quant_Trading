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
    ds = TimeSeriesDataset(factor_df, label_series, cfg["seq_len"])
    return {"train": DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)}
