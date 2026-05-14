"""
A-share Kronos prediction test.
Usage:
    python test_akshare.py --stock 600036            # 招商银行, daily, predict 30 trading days
    python test_akshare.py --stock 000001 --days 60  # 平安银行, predict 60 trading days
    python test_akshare.py --stock 300750 --model small --device cpu
"""

import argparse
import sys
import os
from datetime import datetime, timedelta

# ── HuggingFace mirror (China) + SSL workaround ───────────────────────────────
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HUGGINGFACE_HUB_VERBOSITY", "warning")
# Disable XET chunk-transfer protocol so downloads go through normal HTTPS
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

import requests as _requests
from urllib.parse import urlparse as _urlparse

_HF_HOSTS = frozenset({
    "huggingface.co", "hf-mirror.com",
    "xethub.hf.co", "cas-bridge.xethub.hf.co",
    "cdn-lfs.huggingface.co", "cdn-lfs-us-1.huggingface.co",
})

_orig_send = _requests.Session.send
def _send_no_verify(self, request, **kwargs):
    host = _urlparse(request.url).hostname or ""
    if any(host == h or host.endswith("." + h) for h in _HF_HOSTS):
        kwargs["verify"] = False
    return _orig_send(self, request, **kwargs)
_requests.Session.send = _send_no_verify

import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless-safe; change to "TkAgg" / "MacOSX" if you want a window
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── Kronos imports (from local model/ directory) ─────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from model import Kronos, KronosTokenizer, KronosPredictor


# ── helpers ───────────────────────────────────────────────────────────────────

def _normalise_df(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to Kronos standard and fill optional fields."""
    rename = {
        "日期": "timestamps", "date": "timestamps",
        "开盘": "open",  "open": "open",
        "最高": "high",  "high": "high",
        "最低": "low",   "low": "low",
        "收盘": "close", "close": "close",
        "成交量": "volume", "volume": "volume",
        "成交额": "amount", "amount": "amount",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    df = df.sort_values("timestamps").reset_index(drop=True)
    for col in ("volume", "amount"):
        if col not in df.columns:
            df[col] = 0.0
    return df


def _fetch_via_akshare(stock_code: str, start: str, end: str) -> pd.DataFrame:
    import time, akshare as ak
    for attempt in range(1, 4):
        try:
            print(f"[AKShare] attempt {attempt}/3  {stock_code}  {start}→{end}")
            raw = ak.stock_zh_a_hist(
                symbol=stock_code, period="daily",
                start_date=start, end_date=end, adjust="qfq",
            )
            if raw is not None and not raw.empty:
                return _normalise_df(raw)
            raise ValueError("empty response")
        except Exception as e:
            print(f"[AKShare] attempt {attempt} failed: {e}")
            if attempt < 3:
                time.sleep(3 * attempt)
    raise RuntimeError("AKShare failed after 3 attempts")


def _fetch_via_baostock(stock_code: str, start: str, end: str) -> pd.DataFrame:
    import baostock as bs
    # BaoStock uses sh./sz. prefix format
    if stock_code.startswith(("6", "9")):
        bs_code = f"sh.{stock_code}"
    else:
        bs_code = f"sz.{stock_code}"
    start_fmt = f"{start[:4]}-{start[4:6]}-{start[6:]}"
    end_fmt   = f"{end[:4]}-{end[4:6]}-{end[6:]}"
    print(f"[BaoStock] fetching {bs_code}  {start_fmt}→{end_fmt}")
    lg = bs.login()
    try:
        rs = bs.query_history_k_data_plus(
            bs_code,
            "date,open,high,low,close,volume,amount",
            start_date=start_fmt, end_date=end_fmt,
            frequency="d", adjustflag="2",   # 前复权
        )
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            raise ValueError("BaoStock returned no rows")
        raw = pd.DataFrame(rows, columns=["date","open","high","low","close","volume","amount"])
        for c in ("open","high","low","close","volume","amount"):
            raw[c] = pd.to_numeric(raw[c], errors="coerce")
        raw = raw.dropna(subset=["open","close"])
        raw = raw.rename(columns={"date": "timestamps"})
        return _normalise_df(raw)
    finally:
        bs.logout()


def fetch_akshare(stock_code: str, lookback_days: int = 600) -> pd.DataFrame:
    """Fetch daily A-share K-line; falls back to BaoStock if AKShare fails."""
    start = (datetime.today() - timedelta(days=lookback_days)).strftime("%Y%m%d")
    end   = datetime.today().strftime("%Y%m%d")

    try:
        df = _fetch_via_akshare(stock_code, start, end)
    except Exception as e:
        print(f"[AKShare] all attempts failed ({e}), switching to BaoStock ...")
        df = _fetch_via_baostock(stock_code, start, end)

    print(f"[Data] got {len(df)} rows  "
          f"({df['timestamps'].iloc[0].date()} → {df['timestamps'].iloc[-1].date()})")
    return df


def future_trading_dates(last_date: datetime, n: int) -> list[datetime]:
    """Generate n future weekday dates (simplified; no holiday calendar)."""
    dates, cur = [], last_date + timedelta(days=1)
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)
    return dates


def plot_result(hist_df: pd.DataFrame, pred_df: pd.DataFrame,
                future_dates: list, stock_code: str, output_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    # ── price ────────────────────────────────────────────────────────────────
    display_hist = hist_df.tail(120)
    ax1.plot(display_hist["timestamps"], display_hist["close"],
             label="Historical close", color="#1f77b4", linewidth=1.8)
    ax1.plot(future_dates[:len(pred_df)], pred_df["close"].values[:len(future_dates)],
             label="Predicted close", color="#ff7f0e", linewidth=1.8, linestyle="--", marker="o", markersize=3)
    ax1.axvline(future_dates[0], color="red", linestyle=":", alpha=0.6)
    ax1.set_ylabel("Price (CNY)")
    ax1.set_title(f"Kronos forecast — {stock_code}")
    ax1.legend()
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    ax1.grid(alpha=0.3)

    # ── predicted volume ─────────────────────────────────────────────────────
    pred_dates = future_dates[:len(pred_df)]
    ax2.bar(pred_dates, pred_df["volume"].values[:len(pred_dates)],
            color="#ff7f0e", alpha=0.7, label="Predicted volume")
    ax2.set_ylabel("Volume (lots)")
    ax2.legend()
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"[Plot] saved → {output_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Kronos A-share prediction test")
    parser.add_argument("--stock",  required=True,        help="6-digit A-share code, e.g. 600036")
    parser.add_argument("--days",   type=int, default=30, help="Trading days to predict (default: 30)")
    parser.add_argument("--lookback", type=int, default=400, help="Context bars fed to model (default: 400, max 512)")
    parser.add_argument("--history", type=int, default=600, help="Calendar days of history to fetch (default: 600)")
    parser.add_argument("--model",  default="small",      help="Kronos model size: mini | small | base (default: small)")
    parser.add_argument("--device", default="cpu",        help="Device: cpu | cuda:0 (default: cpu)")
    parser.add_argument("--samples", type=int, default=1, help="Number of sample paths to average (default: 1)")
    parser.add_argument("--output", default=None,         help="Output directory (default: ./output)")
    args = parser.parse_args()

    output_dir = args.output or os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)

    # 1. fetch data
    df = fetch_akshare(args.stock, lookback_days=args.history)

    lookback = min(args.lookback, len(df) - args.days - 1, 512)
    if lookback <= 0:
        sys.exit("Not enough historical data to predict.")

    # 2. load model
    tokenizer_id = "NeoQuasar/Kronos-Tokenizer-base"
    model_id     = f"NeoQuasar/Kronos-{args.model}"
    print(f"[Kronos] loading tokenizer={tokenizer_id}  model={model_id} ...")
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
    model     = Kronos.from_pretrained(model_id)
    predictor = KronosPredictor(model, tokenizer, device=args.device, max_context=512)
    print("[Kronos] model ready")

    # 3. prepare input slice
    x_df        = df.loc[len(df)-lookback:, ["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    x_timestamp = df.loc[len(df)-lookback:, "timestamps"].reset_index(drop=True)

    future_dates = future_trading_dates(df["timestamps"].iloc[-1], args.days)
    y_timestamp  = pd.Series(future_dates)

    print(f"[Kronos] context={len(x_df)} bars  predict={args.days} trading days  "
          f"({future_dates[0].date()} → {future_dates[-1].date()})")

    # 4. predict
    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=args.days,
        T=1.0,
        top_p=0.9,
        sample_count=args.samples,
        verbose=True,
    )

    # 5. summary
    last_close = df["close"].iloc[-1]
    pred_close = pred_df["close"].iloc[-1]
    change_pct = (pred_close / last_close - 1) * 100
    print("\n" + "=" * 55)
    print(f"  Stock          : {args.stock}")
    print(f"  Last close     : {last_close:.2f} CNY")
    print(f"  Predicted close: {pred_close:.2f} CNY  ({change_pct:+.2f}%)")
    print(f"  Pred high      : {pred_df['high'].max():.2f}")
    print(f"  Pred low       : {pred_df['low'].min():.2f}")
    print(f"  Pred avg vol   : {pred_df['volume'].mean():,.0f} lots")
    print("=" * 55)

    # save CSV
    csv_path = os.path.join(output_dir, f"{args.stock}_prediction.csv")
    pred_df.index = future_dates[:len(pred_df)]
    pred_df.to_csv(csv_path, encoding="utf-8-sig")
    print(f"[Output] CSV  → {csv_path}")

    # 6. plot
    chart_path = os.path.join(output_dir, f"{args.stock}_prediction.png")
    plot_result(df, pred_df, future_dates, args.stock, chart_path)


if __name__ == "__main__":
    main()
