"""Shared data / feature / backtest code for the NSE daily version.
Deliberately has NO torch dependency, so the GitHub Actions runner only needs
numpy, pandas, yfinance and onnxruntime."""
import time
import numpy as np
import pandas as pd

SEQ_LEN = 20            # trading days fed to the model
COST_BPS = 15.0         # cost per side, per 100% of portfolio traded (brokerage + STT + slippage, conservative)
TRADING_DAYS = 252
BENCH = "^NSEI"         # NIFTY 50 index on Yahoo Finance
TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "ITC.NS", "SBIN.NS", "LT.NS", "BHARTIARTL.NS", "AXISBANK.NS",
    "KOTAKBANK.NS", "HINDUNILVR.NS", "MARUTI.NS", "SUNPHARMA.NS", "BAJFINANCE.NS",
]
FEATURE_COLS = ["ret_1", "ret_5", "ret_20", "hl_range", "body_ratio",
                "vol_z", "realized_vol", "dist_ma50", "rsi", "mkt_ret_1"]
THR_GRID = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62]


# ---------------------------------------------------------------- data
def fetch_history(symbol, period="10y"):
    """Daily OHLCV from Yahoo Finance (free, end-of-day, split/dividend adjusted)."""
    import yfinance as yf
    last_err = None
    for _ in range(3):
        try:
            df = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True)
            if df is not None and len(df) > 60:
                df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
                idx = pd.to_datetime(df.index)
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                df.index = idx.normalize()
                df = df[~df.index.duplicated(keep="last")]
                df = df[df["close"] > 0].dropna()
                return df
            last_err = RuntimeError("empty / too short")
        except Exception as e:
            last_err = e
        time.sleep(2)
    raise RuntimeError(f"Could not download {symbol}: {last_err}")


def build_features(df, mkt_ret):
    """Every feature uses only data up to and including that day's close (no look-ahead).
    next_ret is the LABEL (next day's log return) and is never a feature."""
    d = df.copy()
    c = d["close"]
    d["ret_1"] = np.log(c / c.shift(1))
    d["ret_5"] = np.log(c / c.shift(5))
    d["ret_20"] = np.log(c / c.shift(20))
    d["hl_range"] = (d["high"] - d["low"]) / c
    d["body_ratio"] = (c - d["open"]) / (d["open"] + 1e-9)
    vm = d["volume"].rolling(20).mean()
    vs = d["volume"].rolling(20).std() + 1e-8
    d["vol_z"] = (d["volume"] - vm) / vs
    d["realized_vol"] = d["ret_1"].rolling(20).std()
    d["dist_ma50"] = c / c.rolling(50).mean() - 1.0
    delta = c.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = (100 - 100 / (1 + up / (dn + 1e-9))) / 100.0 - 0.5
    d["mkt_ret_1"] = mkt_ret.reindex(d.index).fillna(0.0)
    d["next_ret"] = d["ret_1"].shift(-1)
    return d.dropna(subset=FEATURE_COLS)


def make_windows(df, mu, sd, with_target=True):
    """Window ending on day i (inclusive) -> predicts day i+1. Returns X, decision dates, next-day log returns."""
    vals = ((df[FEATURE_COLS].values - mu) / sd).astype(np.float32)
    rets = df["next_ret"].values
    last = len(df) - 1 if with_target else len(df)
    X, dates, r = [], [], []
    for i in range(SEQ_LEN - 1, last):
        X.append(vals[i - SEQ_LEN + 1:i + 1])
        dates.append(df.index[i])
        r.append(rets[i])
    if not X:
        return np.zeros((0, SEQ_LEN, len(FEATURE_COLS)), np.float32), [], np.array([], np.float32)
    return np.stack(X), dates, np.array(r, dtype=np.float32)


def split_dates(all_dates, train_frac=0.70, val_frac=0.85):
    u = np.array(sorted(set(all_dates)))
    return u[int(len(u) * train_frac)], u[int(len(u) * val_frac)]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------- backtest
def perf_metrics(net):
    net = pd.Series(net).fillna(0.0)
    n = len(net)
    if n == 0:
        return {}
    eq = (1 + net).cumprod()
    total = float(eq.iloc[-1] - 1)
    ann = float(eq.iloc[-1] ** (TRADING_DAYS / n) - 1)
    sd = net.std()
    sharpe = float(net.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    dd = float(((eq - eq.cummax()) / eq.cummax()).min())
    return {"total_return_pct": round(total * 100, 2), "ann_return_pct": round(ann * 100, 2),
            "sharpe": round(sharpe, 2), "max_drawdown_pct": round(dd * 100, 2), "days": int(n)}


def backtest_long_flat(pred, rets, thr, cost_bps=COST_BPS):
    """pred, rets: DataFrames (decision-date x ticker). Equal-weight all stocks with p_up > thr, else cash.
    Costs charged on every change in portfolio weights."""
    long = (pred > thr) & rets.notna()
    n = long.sum(axis=1)
    w = long.astype(float).div(n.replace(0, np.nan), axis=0).fillna(0.0)
    gross = (w * rets.fillna(0.0)).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    net = gross - turnover * cost_bps / 1e4
    info = {"turnover_per_year": round(float(turnover.mean() * TRADING_DAYS), 1),
            "exposure_pct": round(float((n > 0).mean() * 100), 1)}
    return net, info
