import pandas as pd

def build_signal_frame(index, predictions):
    return pd.Series(predictions, index=index, name="score")
