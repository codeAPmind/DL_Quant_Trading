import pandas as pd
from src.data_layer.factor_engine import FactorEngine

def test_custom_factor_generation():
    df = pd.DataFrame({"ROC20": [0.2], "STD20": [0.1]})
    out = FactorEngine().add_custom_factors(df)
    assert "vol_adj_mom" in out.columns
