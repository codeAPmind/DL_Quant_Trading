class TopKStrategy:
    def __init__(self, config):
        self.topk = config["strategy"]["topk"]
        self.n_drop = config["strategy"]["n_drop"]

    def generate_portfolio(self, predictions, current_holdings):
        ranked = predictions.sort_values(ascending=False)
        top_candidates = ranked.head(self.topk + self.n_drop).index.tolist()
        keep = [s for s in current_holdings if s in top_candidates]
        need = self.topk - len(keep)
        new_picks = [s for s in ranked.index if s not in keep][:need]
        target = keep + new_picks
        if not target:
            return {}
        # Score-weighted allocation (long-only) helps suppress weak names.
        score_slice = ranked.loc[target]
        min_score = float(score_slice.min())
        shifted = score_slice - min_score + 1e-8
        total = float(shifted.sum())
        if total <= 0:
            return {s: 1.0 / len(target) for s in target}
        return {s: float(shifted.loc[s] / total) for s in target}
