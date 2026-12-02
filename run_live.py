"""Daily inference (no torch). Run by GitHub Actions after the NSE close."""
import json
import datetime
import numpy as np
import onnxruntime as ort

from common import SEQ_LEN, BENCH, TICKERS, FEATURE_COLS, fetch_history, build_features, make_windows, sigmoid


def main(model_path="docs/quant_model.onnx", out_path="docs/live_state.json"):
    session = ort.InferenceSession(model_path)
    sc = json.load(open("docs/scaler.json"))
    mu, sd = np.array(sc["mu"]), np.array(sc["sd"])
    metrics = json.load(open("docs/backtest_metrics.json"))
    thr = metrics["threshold"]

    bench = fetch_history(BENCH, period="2y")
    mkt_ret = np.log(bench["close"] / bench["close"].shift(1))

    stocks = {}
    for t in TICKERS:
        try:
            df = build_features(fetch_history(t, period="2y"), mkt_ret)
            X, dates, _ = make_windows(df, mu, sd, with_target=False)
            if len(X) < 5:
                continue
            X = X[-60:]
            dates = dates[-60:]
            logit, vol = session.run(None, {"features": X.astype(np.float32)})
            p = sigmoid(logit.ravel())
            tail = df.iloc[-120:]
            pmap = {d: float(x) for d, x in zip(dates, p)}
            candles = []
            for d, row in tail.iterrows():
                pu = pmap.get(d)
                candles.append({"time": d.strftime("%Y-%m-%d"), "open": round(float(row["open"]), 2),
                                "high": round(float(row["high"]), 2), "low": round(float(row["low"]), 2),
                                "close": round(float(row["close"]), 2),
                                "p_up": None if pu is None else round(pu, 4),
                                "signal": None if pu is None else ("LONG" if pu > thr else "FLAT")})
            last = df.iloc[-1]
            prev = df.iloc[-2]
            stocks[t] = {"name": t.replace(".NS", ""), "price": round(float(last["close"]), 2),
                         "change_pct": round(float((last["close"] / prev["close"] - 1) * 100), 2),
                         "p_up": round(float(p[-1]), 4), "signal": "LONG" if p[-1] > thr else "FLAT",
                         "pred_vol_pct": round(float(vol.ravel()[-1]), 3),
                         "last_date": df.index[-1].strftime("%Y-%m-%d"), "candles": candles}
        except Exception as e:
            print("SKIP", t, e)
    if not stocks:
        raise SystemExit("No ticker produced a prediction - not overwriting live_state.json")

    payload = {
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "last_data_date": max(s["last_date"] for s in stocks.values()),
        "threshold": thr,
        "model": "2-layer GRU + LayerNorm, up-probability + volatility heads (ONNX)",
        "backtest": metrics,
        "longs": sorted([k for k, s in stocks.items() if s["signal"] == "LONG"]),
        "stocks": stocks,
    }
    json.dump(payload, open(out_path, "w"))
    print("Updated", out_path, "stocks:", len(stocks), "longs:", len(payload["longs"]))


if __name__ == "__main__":
    main()
