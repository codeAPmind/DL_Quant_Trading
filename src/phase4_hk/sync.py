import pandas as pd

class AHDataSynchronizer:
    def align_calendars(self, a_dates, h_dates):
        return sorted(set(a_dates) & set(h_dates))

    def merge_universe(self, a_factors, h_factors, common_dates):
        return pd.concat([a_factors.loc[common_dates], h_factors.loc[common_dates]], axis=0).sort_index()
