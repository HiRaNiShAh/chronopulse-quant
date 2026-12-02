# ChronoPulse — Live ONNX Quant Terminal

A small end-to-end ML-in-production project, running at **$0/month**:

- **Training** (`train_and_export.py`): GRU + volatility head on real Binance 15m candles (BTC/ETH/SOL),
  train-only feature standardisation, walk-forward split, fees included, exported to ONNX.
- **Live inference** (`run_live.py` + GitHub Actions, every 15 min): fetches fresh candles, runs the ONNX model,
  commits `docs/live_state.json`.
- **Frontend** (`docs/index.html`, GitHub Pages): live candlesticks over Binance WebSocket + model signals.

## Setup

1. Train once (PC, Colab or Kaggle):
   ```bash
   pip install -r requirements-train.txt
   python train_and_export.py   # -> docs/quant_model.onnx, scaler.json, backtest_metrics.json
   python run_live.py           # -> docs/live_state.json
   ```
2. Push to a **public** repo, then Settings → Pages → Branch `main`, folder `/docs`.
3. Settings → Actions → General → Workflow permissions → *Read and write*. Trigger the workflow once manually.

## Honest limitations

- Training data is ~1000 candles (~10 days); the out-of-sample window is short. Treat the metrics as a pipeline
  demo, not a trading edge. Compare against the buy-and-hold figure shown on the dashboard.
- Scheduled GitHub Actions runs can be delayed, and GitHub disables schedules on repos with 60 days of no activity
  (the bot's commits normally count, but check the Actions tab occasionally).
- Binance may block some regions; the code uses `data-api.binance.vision` first and falls back to other hosts.
