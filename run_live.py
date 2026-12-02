"""Live inference (no torch). Run by GitHub Actions every 15 min."""
import json
import datetime
import numpy as np
import onnxruntime as ort

from common import SEQ_LEN, FEATURE_COLS, SYMBOLS, fetch_klines, build_features, softmax

LABELS = ["SHORT", "FLAT", "LONG"]


def main(model_path="docs/quant_model.onnx", out_path="docs/live_state.json"):
    session = ort.InferenceSession(model_path)
    sc = json.load(open("docs/scaler.json"))
    mu, sd = np.array(sc["mu"], dtype=np.float32), np.array(sc["sd"], dtype=np.float32)
    assets = {}
    for sym in SYMBOLS:
        df = build_features(fetch_klines(sym, "15m", 150)).dropna().reset_index(drop=True)
        vals = ((df[FEATURE_COLS].values.astype(np.float32)) - mu) / sd
        hist = []
        for i in range(len(df) - 40, len(df)):
            w = vals[i - SEQ_LEN + 1:i + 1][None]  # window ends at candle i (inclusive) -> uses only known data
            lg, vp = session.run(None, {"features": w})
            p = softmax(lg[0])
            row = df.iloc[i]
            hist.append({"time": int(row["open_time"] // 1000), "open": round(float(row["open"]), 4),
                         "high": round(float(row["high"]), 4), "low": round(float(row["low"]), 4),
                         "close": round(float(row["close"]), 4),
                         "signal": LABELS[int(np.argmax(p))], "confidence": round(float(p.max()) * 100, 1),
                         "probs": [round(float(x) * 100, 1) for x in p], "vol": round(float(vp[0][0]), 4)})
        last, lrow = hist[-1], df.iloc[-1]
        assets[sym] = {
            "price": last["close"], "signal": last["signal"],
            "probabilities": dict(zip(LABELS, last["probs"])),
            "predicted_vol_pct": last["vol"],
            "realized_vol_pct": round(float(lrow["realized_vol"]) * 100, 3),
            "flow_imbalance": round(float(lrow["flow_imbalance"]), 3),
            "candles": hist,
        }
    payload = {
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "model_architecture": "2-layer GRU + LayerNorm + volatility head (ONNX)",
        "backtest": json.load(open("docs/backtest_metrics.json")),
        "assets": assets,
    }
    json.dump(payload, open(out_path, "w"), indent=2)
    print("Updated", out_path)


if __name__ == "__main__":
    main()
