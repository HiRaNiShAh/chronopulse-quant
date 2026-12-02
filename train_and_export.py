"""Run ONCE on your PC / Google Colab / Kaggle (needs torch + onnx).
    pip install -r requirements-train.txt
    python train_and_export.py
Writes docs/quant_model.onnx and docs/backtest_metrics.json, then run run_live.py."""
import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from common import SEQ_LEN, FEE_BPS, FEATURE_COLS, SYMBOLS, fetch_klines, build_features

torch.manual_seed(7)
np.random.seed(7)


class CandleQuantNet(nn.Module):
    def __init__(self, in_features=6, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(in_features, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.norm = nn.LayerNorm(hidden_dim)
        self.policy_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.GELU(), nn.Linear(32, 3))  # SHORT, FLAT, LONG
        self.vol_head = nn.Sequential(nn.Linear(hidden_dim, 16), nn.GELU(), nn.Linear(16, 1), nn.Softplus())

    def forward(self, x):
        out, _ = self.gru(x)
        h = self.norm(out[:, -1, :])
        return self.policy_head(h), self.vol_head(h)


def make_windows(df, mu=None, sd=None):
    vals = df[FEATURE_COLS].values.astype(np.float32)
    if mu is not None:
        vals = (vals - mu) / sd
    rets = df["next_ret"].values.astype(np.float32)
    thr = (FEE_BPS / 1e4) * 1.2
    X, yc, yv, rr = [], [], [], []
    for i in range(SEQ_LEN, len(df) - 1):
        X.append(vals[i - SEQ_LEN:i])
        r = rets[i - 1]  # label = return of the candle AFTER the window's last candle
        yc.append(2 if r > thr else (0 if r < -thr else 1))
        yv.append(abs(r) * 100.0)
        rr.append(r)
    return np.array(X), np.array(yc), np.array(yv, dtype=np.float32), np.array(rr, dtype=np.float32)


def main():
    os.makedirs("docs", exist_ok=True)
    dfs = []
    for s in SYMBOLS:
        d = build_features(fetch_klines(s, "15m", 1000)).dropna().reset_index(drop=True)
        dfs.append(d)

    # standardise with TRAIN-only statistics (stored for live inference)
    train_parts = [d.iloc[: int(len(d) * 0.75)] for d in dfs]
    allx = np.concatenate([p[FEATURE_COLS].values for p in train_parts]).astype(np.float32)
    mu, sd = allx.mean(0), allx.std(0) + 1e-8
    np.savez("docs/scaler.npz", mu=mu, sd=sd)
    json.dump({"mu": mu.tolist(), "sd": sd.tolist()}, open("docs/scaler.json", "w"))

    Xs, ycs, yvs = [], [], []
    for p in train_parts:
        X, yc, yv, _ = make_windows(p, mu, sd)
        Xs.append(X); ycs.append(yc); yvs.append(yv)
    X_train, yc_train, yv_train = np.concatenate(Xs), np.concatenate(ycs), np.concatenate(yvs)

    btc = dfs[0]
    split = int(len(btc) * 0.75)
    X_test, _, _, ret_test = make_windows(btc.iloc[split:], mu, sd)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CandleQuantNet(len(FEATURE_COLS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(yc_train), torch.tensor(yv_train)),
                        batch_size=64, shuffle=True)
    for epoch in range(25):
        model.train()
        for bx, byc, byv in loader:
            bx, byc, byv = bx.to(dev), byc.to(dev), byv.to(dev)
            logits, vp = model(bx)
            loss = ce(logits, byc) + 0.25 * mse(vp.squeeze(-1), byv)
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.tensor(X_test).to(dev))
    actions = logits.softmax(-1).cpu().numpy().argmax(1) - 1  # -1 short, 0 flat, +1 long
    fee = FEE_BPS / 1e4
    pos_change = np.abs(np.diff(actions, prepend=0))
    net = actions * ret_test - pos_change * fee * 0.5
    equity = np.cumprod(1.0 + net)
    sharpe = float(net.mean() / (net.std() + 1e-9) * np.sqrt(365 * 96))
    peak = np.maximum.accumulate(equity)
    max_dd = float(((equity - peak) / peak).min() * 100)
    bh = float(np.prod(1.0 + ret_test) - 1) * 100  # buy & hold benchmark over same window

    m = model.cpu().eval()
    torch.onnx.export(m, torch.randn(1, SEQ_LEN, len(FEATURE_COLS)), "docs/quant_model.onnx",
                      input_names=["features"], output_names=["action_logits", "vol_pred"],
                      dynamic_axes={"features": {0: "batch"}})

    metrics = {
        "oos_sharpe": round(sharpe, 2),
        "oos_max_dd_pct": round(max_dd, 2),
        "oos_net_return_pct": round(float((equity[-1] - 1) * 100), 2),
        "buy_hold_return_pct": round(bh, 2),
        "oos_candles": int(len(ret_test)),
        "fee_bps": FEE_BPS,
        "equity_curve": [round(float(x), 4) for x in equity[-120:]],
    }
    json.dump(metrics, open("docs/backtest_metrics.json", "w"), indent=2)
    print("Done. OOS Sharpe", metrics["oos_sharpe"], "| net return %", metrics["oos_net_return_pct"],
          "| buy&hold %", metrics["buy_hold_return_pct"])


if __name__ == "__main__":
    main()
