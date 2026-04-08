import pandas as pd

def build_signal_frame(index, predictions):
    return pd.Series(predictions, index=index, name="score")


def build_diagnostics(scores: pd.Series, labels: pd.Series, n_quantiles: int = 5) -> pd.DataFrame:
    aligned = pd.concat([scores.rename("score"), labels.rename("label")], axis=1).dropna()
    if aligned.empty:
        return pd.DataFrame(
            [{"metric": "ic_mean", "value": 0.0}, {"metric": "rank_ic_mean", "value": 0.0}, {"metric": "qspread_mean", "value": 0.0}]
        )

    rows = []
    for dt, g in aligned.groupby(level=0):
        if len(g) < max(10, n_quantiles):
            continue
        ic = g["score"].corr(g["label"], method="pearson")
        rank_ic = g["score"].corr(g["label"], method="spearman")
        try:
            bucket = pd.qcut(g["score"], q=n_quantiles, labels=False, duplicates="drop")
            top = g.loc[bucket == bucket.max(), "label"].mean()
            bottom = g.loc[bucket == bucket.min(), "label"].mean()
            qspread = top - bottom
        except Exception:
            qspread = 0.0
        rows.append({"date": dt, "ic": ic, "rank_ic": rank_ic, "qspread": qspread})

    daily = pd.DataFrame(rows)
    if daily.empty:
        return pd.DataFrame(
            [{"metric": "ic_mean", "value": 0.0}, {"metric": "rank_ic_mean", "value": 0.0}, {"metric": "qspread_mean", "value": 0.0}]
        )

    return pd.DataFrame(
        [
            {"metric": "ic_mean", "value": float(daily["ic"].mean())},
            {"metric": "rank_ic_mean", "value": float(daily["rank_ic"].mean())},
            {"metric": "qspread_mean", "value": float(daily["qspread"].mean())},
            {"metric": "ic_std", "value": float(daily["ic"].std(ddof=0))},
            {"metric": "rank_ic_std", "value": float(daily["rank_ic"].std(ddof=0))},
        ]
    )
