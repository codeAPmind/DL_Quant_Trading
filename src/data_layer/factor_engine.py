import pandas as pd

class FactorEngine:
    def add_custom_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if {"ROC20", "STD20"}.issubset(out.columns):
            out["vol_adj_mom"] = out["ROC20"] / out["STD20"].replace(0, pd.NA)
        return out
