import numpy as np
import torch

class LSTMTrainer:
    def __init__(self, model, config):
        self.device = config["training"].get("device", "cpu")
        self.model = model.to(self.device)
        self.cfg = config
        self.opt = torch.optim.Adam(
            model.parameters(),
            lr=config["training"]["lr"],
            weight_decay=config["training"].get("weight_decay", 0.0),
        )
        self.loss_fn = torch.nn.MSELoss()
        self.best_ic = -1e9

    def train_epoch(self, loader):
        self.model.train()
        total = 0.0
        n_steps = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            p = self.model(x)
            loss = self.loss_fn(p, y)
            if not torch.isfinite(loss):
                continue
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["training"].get("gradient_clip", 1.0))
            self.opt.step()
            total += loss.item()
            n_steps += 1
        return total / max(n_steps, 1)

    def evaluate(self, loader):
        self.model.eval()
        preds, ys = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)
                pred = self.model(x).cpu().numpy().ravel()
                preds.extend(pred)
                ys.extend(y.numpy().ravel())
        if len(preds) < 2:
            return 0.0
        preds = np.asarray(preds, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        valid_mask = np.isfinite(preds) & np.isfinite(ys)
        preds, ys = preds[valid_mask], ys[valid_mask]
        if len(preds) < 2:
            return 0.0
        if np.std(preds) == 0.0 or np.std(ys) == 0.0:
            return 0.0
        ic = float(np.corrcoef(preds, ys)[0, 1])
        return ic if np.isfinite(ic) else 0.0

    def fit(self, train_loader, valid_loader):
        epochs = self.cfg["training"]["epochs"]
        patience = self.cfg["training"].get("patience", 10)
        wait = 0
        history = []
        best_state = None
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_ic = self.evaluate(valid_loader)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_ic": val_ic})
            print(f"[phase2] epoch={epoch} train_loss={train_loss:.6f} val_ic={val_ic:.5f}")
            if val_ic > self.best_ic:
                self.best_ic = val_ic
                wait = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    print(f"[phase2] early stop at epoch {epoch}")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history
