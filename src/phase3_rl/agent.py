import numpy as np

class RLPortfolioManager:
    def __init__(self, config, train_env=None, eval_env=None):
        self.config = config

    def predict(self, observation):
        n = self.config["env"]["n_stocks"]
        return np.ones(n) / n
