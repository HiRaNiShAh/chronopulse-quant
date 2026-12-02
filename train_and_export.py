"""Run ONCE on Colab / PC (needs torch + onnx + yfinance):
    pip install -r requirements-train.txt
    python train_and_export.py     # -> docs/quant_model.onnx, scaler.json, backtest_metrics.json
    python run_live.py             # -> docs/live_state.json
Honest protocol: chronological train / validation / test split, scaler fitted on train only,
signal threshold chosen on VALIDATION only, test reported once, costs included, Nifty benchmark."""
import os
import json
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from common import (SEQ_LEN, COST_BPS, BENCH, TICKERS, FEATURE_COLS, THR_GRID, TRADING_DAYS,
                     fetch_history, build_features, make_windows, split_dates, sigmoid,
                     backtest_long_flat, perf_metrics)

torch.manual_seed(7)
np.random.seed(7)


class CandleQuantNet(nn.Module):
    def __init__(self, in_features, hidden=48):
        super().__init__()
        self.gru = nn.GRU(in_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.norm = nn.LayerNorm(hidden)
        self.up_head = nn.Sequential(nn.Linear(hidden, 24), nn.GELU(), nn.Linear(24, 1))
        self.vol_head = nn.Sequential(nn.Linear(hidden, 12), nn.GELU(), nn.Linear(12, 1), nn.Softplus())

    def forward(self, x):
        out, _ = self.gru(x)
        h = self.norm(out[:, -1, :])
        return self.up_head(h), self.vol_head(h)


def predict(model, X):
    model.eval()
    with torch.no_grad():
        logit, _ = model(torch.tensor(X))
    return sigmoid(logit.numpy().ravel())


def main():
    os.makedirs("docs", exist_ok=True)
    bench = fetch_history(BENCH)
    mkt_ret = np.log(bench["close"] / bench["close"].shift(1))

    data = {}
    for t in TICKERS:
        try:
            data[t] = build_features(fetch_history(t), mkt_ret)
            print("ok", t, len(data[t]))
        except Exception as e:
            print("SKIP", t, e)
    if len(data) < 5:
        raise SystemExit("Too few tickers downloaded - check internet / yfinance.")

    all_dates = sorted(set().union(*[set(d.index) for d in data.values()]))
    train_end, val_end = split_dates(all_dates)
    print("train_end", train_end.date(), "val_end", val_end.date())

    train_rows = np.concatenate([d.loc[d.index <= train_end, FEATURE_COLS].values for d in data.values()])
    mu, sd = train_rows.mean(0), train_rows.std(0) + 1e-8
    json.dump({"mu": mu.tolist(), "sd": sd.tolist(), "features": FEATURE_COLS, "seq_len": SEQ_LEN},
              open("docs/scaler.json", "w"))

    buckets = {"train": [], "val": [], "test": []}
    for t, d in data.items():
        X, dates, r = make_windows(d, mu, sd, with_target=True)
        for i, dt in enumerate(dates):
            part = "train" if dt <= train_end else ("val" if dt <= val_end else "test")
            buckets[part].append((t, dt, X[i], r[i]))

    def stack(rows):
        return (np.stack([x[2] for x in rows]),
                np.array([x[3] for x in rows], dtype=np.float32))

    Xtr, rtr = stack(buckets["train"])
    Xva, rva = stack(buckets["val"])
    ytr, yva = (rtr > 0).astype(np.float32), (rva > 0).astype(np.float32)
    vtr, vva = np.abs(rtr) * 100, np.abs(rva) * 100
    print("windows train/val/test:", len(Xtr), len(Xva), len(buckets["test"]))

    model = CandleQuantNet(len(FEATURE_COLS))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    bce, mse = nn.BCEWithLogitsLoss(), nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(vtr)),
                        batch_size=128, shuffle=True)
    best, best_state, bad = 1e9, None, 0
    for epoch in range(40):
        model.train()
        for bx, by, bv in loader:
            lg, vp = model(bx)
            loss = bce(lg.squeeze(-1), by) + 0.25 * mse(vp.squeeze(-1), bv)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lg, vp = model(torch.tensor(Xva))
            vl = (bce(lg.squeeze(-1), torch.tensor(yva)) + 0.25 * mse(vp.squeeze(-1), torch.tensor(vva))).item()
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(best_state)
    print("best val loss", round(best, 4), "epochs", epoch + 1)

    def frame(part):
        rows = buckets[part]
        X, r = stack(rows)
        p = predict(model, X)
        df = pd.DataFrame({"date": [x[1] for x in rows], "ticker": [x[0] for x in rows],
                           "p": p, "ret": np.expm1(r)})
        return df.pivot(index="date", columns="ticker", values="p").sort_index(), \
            df.pivot(index="date", columns="ticker", values="ret").sort_index()

    pv, rv = frame("val")
    pt, rt = frame("test")

    # choose threshold on VALIDATION only
    best_thr, best_sh = THR_GRID[-1], -1e9
    for thr in THR_GRID:
        net, _ = backtest_long_flat(pv, rv, thr)
        sh = perf_metrics(net).get("sharpe", -1e9)
        if net.std() > 0 and sh > best_sh:
            best_thr, best_sh = thr, sh
    print("chosen threshold", best_thr, "val sharpe", best_sh)

    net_v, info_v = backtest_long_flat(pv, rv, best_thr)
    net_t, info_t = backtest_long_flat(pt, rt, best_thr)

    nb = bench["close"].shift(-1) / bench["close"] - 1.0   # Nifty next-day simple return, by decision date
    nifty_t = nb.reindex(pt.index).fillna(0.0)
    ew_t = rt.mean(axis=1).fillna(0.0)

    eq = lambda s: [round(float(x), 4) for x in (1 + s).cumprod()]
    metrics = {
        "universe": list(data.keys()), "benchmark": "NIFTY 50 (^NSEI)",
        "threshold": best_thr, "cost_bps_per_side": COST_BPS,
        "periods": {"train_end": str(train_end.date()), "val_end": str(val_end.date()),
                    "test_start": str(pt.index.min().date()), "test_end": str(pt.index.max().date())},
        "validation": {**perf_metrics(net_v), **info_v},
        "test": {"strategy": {**perf_metrics(net_t), **info_t},
                 "nifty": perf_metrics(nifty_t), "equal_weight": perf_metrics(ew_t)},
        "equity": {"dates": [str(d.date()) for d in pt.index],
                   "strategy": eq(net_t), "nifty": eq(nifty_t), "equal_weight": eq(ew_t)},
    }
    json.dump(metrics, open("docs/backtest_metrics.json", "w"))

    # ---- ONNX export (+ numerical check against torch)
    m = model.cpu().eval()
    dummy = torch.randn(1, SEQ_LEN, len(FEATURE_COLS))
    kw = dict(input_names=["features"], output_names=["up_logit", "vol_pred"],
              dynamic_axes={"features": {0: "batch"}})
    path = "docs/quant_model.onnx"
    try:
        torch.onnx.export(m, dummy, path, dynamo=False, **kw)   # single self-contained file
    except Exception:
        torch.onnx.export(m, dummy, path, **kw)                 # may also write quant_model.onnx.data
    import onnxruntime as ort
    s = ort.InferenceSession(path)
    got = s.run(None, {"features": Xva[:5]})[0].ravel()
    with torch.no_grad():
        want = m(torch.tensor(Xva[:5]))[0].numpy().ravel()
    assert np.allclose(got, want, atol=1e-3), "ONNX output differs from torch!"
    print("ONNX verified. TEST:", metrics["test"])


if __name__ == "__main__":
    main()
