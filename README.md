# ChronoPulse — NSE ONNX Quant Dashboard

Free, end-to-end ML-in-production project on **NSE (NIFTY-50) daily data**:

- **Training** (`train_and_export.py`): GRU with up-probability + volatility heads on 15 NIFTY-50 stocks (Yahoo Finance, ~10 years).
  Chronological train / validation / test split, scaler fitted on train only, signal threshold chosen on validation only,
  transaction costs (15 bps per side), benchmarks vs NIFTY 50 and equal-weight. Exported to ONNX and checked against PyTorch.
- **Daily inference** (`run_live.py` + GitHub Actions, weekdays 16:15 IST after the NSE close): downloads fresh bars,
  runs the ONNX model with onnxruntime (no PyTorch needed), commits `docs/live_state.json`.
- **Dashboard** (`docs/index.html`, GitHub Pages): signals table, candlestick chart with entry markers, out-of-sample equity curve vs NIFTY.

## Setup

1. Train once (Colab / PC):
   ```bash
   pip install -r requirements-train.txt
   python train_and_export.py   # -> docs/quant_model.onnx, scaler.json, backtest_metrics.json
   python run_live.py           # -> docs/live_state.json
   ```
2. Push everything (including all of `docs/`) to a **public** repo.
3. Settings → Pages → Branch `main`, folder `/docs`.
4. Settings → Actions → General → Workflow permissions → *Read and write*. Run the workflow once from the Actions tab.

## Honest limitations

- End-of-day data from Yahoo Finance (free, unofficial): can be delayed or occasionally wrong. Not a real-time feed.
- Long-or-cash only, equal-weight across stocks with P(up) above the threshold. No shorting, no intraday.
- The test window is ~2 years; a good or bad number there is not proof of a tradable edge. Read it next to the NIFTY row.
- GitHub Actions schedules can be delayed, and GitHub pauses scheduled workflows in repos with long inactivity. Check the Actions tab occasionally.
- Not financial advice.
