import numpy as np

class RiskManager:
    def __init__(self, config):
        self.max_position = config.get("max_single_position", 0.10)

    def check_position_limits(self, weights):
        out = {k: min(v, self.max_position) for k, v in weights.items()}
        total = sum(out.values())
        return {k: (v / total if total > 1 else v) for k, v in out.items()}

    def volatility_scaling(self, returns, target_vol=0.15):
        vol = returns.std() * np.sqrt(252)
        return 1.0 if vol <= 0 else float(np.clip(target_vol / vol, 0.3, 1.5))
