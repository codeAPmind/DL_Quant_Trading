import argparse
import os
from pathlib import Path

import pandas as pd


def _fmt_trade_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")


def fetch_tushare_daily(token: str, index_code: str, start_date: str, end_date: str, out_dir: Path) -> Path:
    import tushare as ts

    ts.set_token(token)
    pro = ts.pro_api()

    stocks = pro.index_weight(index_code=index_code, start_date=start_date, end_date=end_date)[["con_code"]]
    ts_codes = sorted(stocks["con_code"].dropna().unique().tolist())
    if not ts_codes:
        raise RuntimeError(f"index_weight returned empty for {index_code}.")

    out_dir.mkdir(parents=True, exist_ok=True)

    for i, code in enumerate(ts_codes, 1):
        df = pro.daily(ts_code=code, start_date=start_date, end_date=end_date)
        if df.empty:
            continue
        df = df.rename(
            columns={
                "trade_date": "date",
                "ts_code": "symbol",
                "vol": "volume",
                "pct_chg": "change",
            }
        )
        df["date"] = _fmt_trade_date(df["date"])
        df = df.sort_values("date")
        keep_cols = ["symbol", "date", "open", "high", "low", "close", "pre_close", "volume", "amount", "change"]
        for c in keep_cols:
            if c not in df.columns:
                df[c] = 0.0
        df[keep_cols].to_csv(out_dir / f"{code}.csv", index=False)
        if i % 100 == 0:
            print(f"fetched {i}/{len(ts_codes)}")

    print(f"csv data saved to: {out_dir}")
    return out_dir


def dump_to_qlib(csv_dir: Path, qlib_dir: Path):
    from qlib.data import D  # noqa: F401
    from qlib.data.dataset import DatasetH  # noqa: F401
    from qlib.data import dump_bin

    qlib_dir.mkdir(parents=True, exist_ok=True)
    dumper = dump_bin.DumpDataAll(
        csv_path=str(csv_dir),
        qlib_dir=str(qlib_dir),
        include_fields="open,high,low,close,pre_close,volume,amount,change",
        symbol_field_name="symbol",
        date_field_name="date",
    )
    dumper.dump()
    print(f"qlib bin data ready: {qlib_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--token", default=os.getenv("TUSHARE_TOKEN", ""))
    parser.add_argument("--index-code", default="000905.SH", help="e.g. 000905.SH")
    parser.add_argument("--start-date", default="20150101")
    parser.add_argument("--end-date", default="20231231")
    parser.add_argument("--csv-dir", default="data/raw/tushare_daily")
    parser.add_argument("--qlib-dir", default=str(Path.home() / ".qlib" / "qlib_data" / "cn_data"))
    args = parser.parse_args()

    if not args.token:
        raise RuntimeError("Missing tushare token. Set --token or env TUSHARE_TOKEN.")

    csv_dir = Path(args.csv_dir)
    qlib_dir = Path(args.qlib_dir)
    fetch_tushare_daily(args.token, args.index_code, args.start_date, args.end_date, csv_dir)
    dump_to_qlib(csv_dir, qlib_dir)


if __name__ == "__main__":
    main()
