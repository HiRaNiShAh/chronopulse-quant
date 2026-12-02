"""Shared data + feature code. Deliberately has NO torch dependency so the
GitHub Actions runner only needs numpy / pandas / requests / onnxruntime."""
import numpy as np
import pandas as pd
import requests

SEQ_LEN = 32
FEE_BPS = 10.0
FEATURE_COLS = ["ret_1", "hl_range", "body_ratio", "vol_z", "realized_vol", "flow_imbalance"]
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

# api.binance.com returns HTTP 451 to US-based cloud runners (GitHub Actions),
# so try the public market-data mirror first, then fall back.
KLINE_HOSTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
    "https://api.binance.us/api/v3/klines",
]

COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_vol", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def fetch_klines(symbol="BTCUSDT", interval="15m", limit=1000):
    last_err = None
    for url in KLINE_HOSTS:
        try:
            r = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": limit}, timeout=15)
            r.raise_for_status()
            df = pd.DataFrame(r.json(), columns=COLS)
            for c in ["open", "high", "low", "close", "volume", "taker_buy_base"]:
                df[c] = df[c].astype(float)
            df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
            return df
        except Exception as e:  # try next mirror
            last_err = e
    raise RuntimeError(f"All kline endpoints failed for {symbol}: {last_err}")


def build_features(df):
    """Features use only past/current candle data (no look-ahead). next_ret is the label."""
    df = df.copy()
    df["ret_1"] = np.log(df["close"] / df["close"].shift(1))
    df["hl_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-9)
    df["body_ratio"] = (df["close"] - df["open"]) / (df["open"] + 1e-9)
    vol_mean = df["volume"].rolling(20).mean()
    vol_std = df["volume"].rolling(20).std() + 1e-8
    df["vol_z"] = (df["volume"] - vol_mean) / vol_std
    df["realized_vol"] = df["ret_1"].rolling(20).std()
    # taker-buy share of volume mapped to [-1, 1] (order-flow imbalance proxy)
    df["flow_imbalance"] = 2.0 * (df["taker_buy_base"] / (df["volume"] + 1e-9)) - 1.0
    df["next_ret"] = df["ret_1"].shift(-1)
    return df


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()
