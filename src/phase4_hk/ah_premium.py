import pandas as pd

class AHPremiumFactor:
    def __init__(self, a_data, h_data, fx_rate):
        self.a_data = a_data
        self.h_data = h_data
        self.fx_rate = fx_rate

    def compute_premium(self, ah_pairs):
        out = {}
        for a, h in ah_pairs.items():
            out[a] = self.a_data.loc[a, "close"] / (self.h_data.loc[h, "close"] * self.fx_rate) - 1
        return pd.DataFrame(out)
