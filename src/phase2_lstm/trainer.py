import numpy as np
import torch

class LSTMTrainer:
    def __init__(self, model, config):
        self.model = model
        self.cfg = config
        self.opt = torch.optim.Adam(model.parameters(), lr=config["training"]["lr"])
        self.loss_fn = torch.nn.MSELoss()

    def train_epoch(self, loader):
        self.model.train()
        total = 0.0
        for x, y in loader:
            p = self.model(x)
            loss = self.loss_fn(p, y)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item()
        return total / max(len(loader), 1)

    def evaluate(self, loader):
        self.model.eval()
        preds, ys = [], []
        with torch.no_grad():
            for x, y in loader:
                preds.extend(self.model(x).numpy().ravel())
                ys.extend(y.numpy().ravel())
        return 0.0 if len(preds) < 2 else float(np.corrcoef(preds, ys)[0, 1])
