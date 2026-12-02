# ChronoPulse — Live ONNX Quant Terminal

[![Live Inference Workflow](https://github.com/HiRaNiShAh/chronopulse-quant/actions/workflows/live_inference.yml/badge.svg)](https://github.com/HiRaNiShAh/chronopulse-quant/actions/workflows/live_inference.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Training-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)
![GitHub Pages](https://img.shields.io/badge/Dashboard-GitHub%20Pages-222222?logo=githubpages&logoColor=white)

An end-to-end, serverless machine learning pipeline for multi-asset cryptocurrency signal generation and live telemetry visualization—trained with **PyTorch**, exported to **ONNX**, executed every 15 minutes via **GitHub Actions**, and served statically on **GitHub Pages** at **$0/month** infrastructure cost.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Model Architecture](#model-architecture)
- [Feature Engineering Methodology](#feature-engineering-methodology)
- [Dataset & Binance API Integration](#dataset--binance-api-integration)
- [Training & ONNX Export](#training--onnx-export)
- [Live Inference](#live-inference)
- [GitHub Actions Automation](#github-actions-automation)
- [GitHub Pages Dashboard Deployment](#github-pages-dashboard-deployment)
- [Repository Structure](#repository-structure)
- [Limitations & Future Improvements](#limitations--future-improvements)

---

## Project Overview

**ChronoPulse** demonstrates a clean separation between **offline model training** and **lightweight production inference**:

1. **Offline Training (`train_and_export.py`)**: Fetches 15-minute OHLCV + taker-buy volume candles for `BTCUSDT`, `ETHUSDT`, and `SOLUSDT` from Binance public market-data mirrors, builds causal microstructure features, fits a train-only z-score scaler, trains a multi-task **2-layer GRU** (`CandleQuantNet`) in PyTorch, evaluates out-of-sample (OOS) net-of-fee performance on held-out `BTCUSDT` candles, and exports the graph to ONNX.
2. **Serverless Live Inference (`run_live.py`)**: Runs with **zero PyTorch dependency** (`onnxruntime`, `numpy`, `pandas`, `requests`). Every 15 minutes, GitHub Actions fetches recent candles, evaluates the last 40 closed 32-candle windows per asset using `docs/quant_model.onnx` and `docs/scaler.json`, and commits the updated `docs/live_state.json`.
3. **Interactive Terminal (`docs/index.html`)**: A static single-page dashboard hosted on GitHub Pages that streams live 15-minute candlesticks via Binance WebSockets, overlays historical `LONG`/`SHORT` model markers, and displays policy probabilities, predicted volatility, order-flow imbalance, and OOS backtest metrics.

> **Note on Research Intent:** ChronoPulse is an ML-in-production and quantitative systems engineering demonstration—not a live trading bot or financial advice. The included model is trained on a small rolling window (~1,000 15-minute candles per asset) to keep the end-to-end pipeline fast and reproducible.

---

## Key Features

- **Decoupled Train vs. Inference Runtimes**: Heavy ML dependencies (`torch`, `onnx`, `onnxscript`) are isolated in `requirements-train.txt`, keeping the GitHub Actions inference environment (`requirements.txt`) minimal and fast.
- **No Look-Ahead Leakage**: Features in `common.py` use strictly current/past candle data, feature standardization (`mu`, `sd`) is computed solely on the 75% training split, and live inference drops the unclosed candle before scoring.
- **Multi-Task Neural Network**: Jointly predicts directional policy logits (`SHORT`, `FLAT`, `LONG`) and next-candle volatility magnitude (`Softplus` regression head).
- **Fee-Aware Target & Evaluation**: Classification dead-zone (`±12 bps`) and OOS backtesting explicitly incorporate `10 bps` (`FEE_BPS = 10.0`) transaction cost assumptions.
- **Resilient Market Data Fetching**: Multi-host Binance REST fallback (`data-api.binance.vision` → `api.binance.com` → `api.binance.us`) avoids region-based HTTP 451 blocks on US-hosted GitHub Actions runners.
- **Zero-Cost Live Terminal**: TradingView `lightweight-charts` candlesticks + Binance WebSocket live price ticks + `Chart.js` OOS equity curve served directly from `docs/`.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Training (Local / Colab / Kaggle)"]
        B1["Binance REST API<br/>(1,000 × 15m candles<br/>BTC, ETH, SOL)"] --> F1["common.py<br/>Causal Feature Engineering<br/>(6 features, seq_len=32)"]
        F1 --> S1["75% / 25% Temporal Split<br/>Train-Only Z-Score Scaler"]
        S1 --> M1["train_and_export.py<br/>CandleQuantNet (PyTorch)<br/>Policy + Volatility Heads"]
        M1 --> E1["ONNX Export & OOS Eval"]
        E1 --> A1["docs/quant_model.onnx<br/>docs/quant_model.onnx.data<br/>docs/scaler.json<br/>docs/backtest_metrics.json"]
    end

    subgraph CI["GitHub Actions (Every 15 min / workflow_dispatch)"]
        B2["Binance REST API<br/>(150 × 15m candles)"] --> F2["common.py<br/>Causal Features"]
        A1 --> R1["run_live.py<br/>ONNX Runtime Inference<br/>(No PyTorch)"]
        F2 --> R1
        R1 --> J1["Commit updated<br/>docs/live_state.json"]
    end

    subgraph Pages["GitHub Pages Static Terminal (docs/index.html)"]
        J1 --> UI["Terminal Dashboard<br/>Signals, Probabilities,<br/>Volatility & Equity Curve"]
        BWS["Binance WebSocket &<br/>Public REST History"] --> UI
    end
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & Core Numerics** | Python 3.11+, NumPy, Pandas, Requests |
| **Model Training & Export** | PyTorch (`nn.GRU`, `LayerNorm`, `AdamW`), ONNX, ONNX Script |
| **Production Inference** | ONNX Runtime (`onnxruntime`) |
| **Automation & Hosting** | GitHub Actions (`cron: '*/15 * * * *'`), GitHub Pages (`/docs`) |
| **Frontend Visualization** | HTML5/CSS3/Vanilla JS, TradingView `lightweight-charts` v4.1.3, Chart.js v4 |
| **Market Data Feeds** | Binance Public REST Klines API & Binance WebSocket Streams |

---

## Model Architecture

`CandleQuantNet` (defined in [`train_and_export.py`](train_and_export.py)) processes a standardized sequence tensor of shape `(batch, 32, 6)` named `"features"`:

```text
Input: (batch, 32, 6)  ──▶  2-Layer GRU (hidden_dim=64, dropout=0.2)
                                 │
                          Final timestep h[-1]: (batch, 64)
                                 │
                          LayerNorm(64)
                         ╱              ╲
          Policy Head                     Volatility Head
   Linear(64→32) → GELU → Linear(32→3)   Linear(64→16) → GELU → Linear(16→1) → Softplus
          │                                       │
   "action_logits" (batch, 3)              "vol_pred" (batch, 1)
   [SHORT, FLAT, LONG]                     Predicted |next_ret| %
```

### 1. Three-Class Policy System (`SHORT`, `FLAT`, `LONG`)

Instead of forcing an always-in-market binary classification, `train_and_export.py` defines a fee-aware dead-zone threshold:

$$\text{thr} = \frac{\text{FEE\_BPS}}{10^4} \times 1.2 = 0.0012 \text{ (12 bps)}$$

For each 32-candle window ending at candle $t$, the target label is computed from the next candle's log return $r_{t+1}$:

| Class Index | Signal | Condition | Interpretation |
| :---: | :--- | :--- | :--- |
| `0` | **`SHORT`** | $r_{t+1} < -0.0012$ | Expected downward move exceeding fee threshold |
| `1` | **`FLAT`** | $-0.0012 \le r_{t+1} \le 0.0012$ | Noise / transaction-cost dead-zone (risk-off) |
| `2` | **`LONG`** | $r_{t+1} > 0.0012$ | Expected upward move exceeding fee threshold |

During live inference, `run_live.py` applies `softmax` to `action_logits` to report calibrated class probabilities (`SHORT %`, `FLAT %`, `LONG %`) and selects `argmax` as the discrete signal.

### 2. Volatility Prediction Head (`vol_pred`)

The auxiliary regression head shares the `LayerNorm` GRU representation and predicts the magnitude of the next candle's return in percentage points:

$$y_{\text{vol}} = |r_{t+1}| \times 100.0$$

A `Softplus` activation constrains predictions to strictly positive values. During training, both heads are optimized jointly with `AdamW` (`lr=1.5e-3`, `weight_decay=1e-4`, `batch_size=64`, `25` epochs):

$$\mathcal{L} = \mathcal{L}_{\text{CE}}(\text{action\_logits}, y_{\text{class}}) + 0.25 \cdot \mathcal{L}_{\text{MSE}}(\text{vol\_pred}, y_{\text{vol}})$$

---

## Feature Engineering Methodology

All 6 features are defined in [`common.py`](common.py) (`build_features`) and shared identically between training and live inference:

| Feature | Formula | Intuition |
| :--- | :--- | :--- |
| `ret_1` | $\ln(\text{close}_t / \text{close}_{t-1})$ | 1-period log return |
| `hl_range` | $(\text{high}_t - \text{low}_t) / (\text{close}_t + 10^{-9})$ | Intrabar high-low range normalized by close |
| `body_ratio` | $(\text{close}_t - \text{open}_t) / (\text{open}_t + 10^{-9})$ | Signed candlestick body relative to open |
| `vol_z` | $(\text{volume}_t - \mu_{20}(\text{vol})) / (\sigma_{20}(\text{vol}) + 10^{-8})$ | 20-candle rolling volume z-score |
| `realized_vol` | $\sigma_{20}(\text{ret\_1})$ | 20-candle rolling realized volatility |
| `flow_imbalance` | $2 \cdot \left(\frac{\text{taker\_buy\_base}_t}{\text{volume}_t + 10^{-9}}\right) - 1$ | Taker-buy order-flow imbalance proxy in $[-1, 1]$ |

**Leakage Prevention:**
- Every feature at row $t$ uses only data from $[t-19, t]$.
- Z-score normalization parameters (`mu`, `sd`) are computed **exclusively** on the first 75% of candles across the three training assets and persisted to `docs/scaler.json`.
- `next_ret = ret_1.shift(-1)` creates a `NaN` on the latest (potentially unclosed) candle from Binance REST; calling `.dropna()` in `run_live.py` guarantees inference only runs on closed candles.

---

## Dataset & Binance API Integration

- **Assets**: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`
- **Interval**: `15m` (15-minute candlesticks)
- **Training Fetch**: `1,000` candles per symbol (~10.4 days per asset; after 20-candle rolling warm-up and target shift, 980 valid rows per symbol, split 75% train / 25% OOS test on `BTCUSDT`)
- **Live Inference Fetch**: `150` candles per symbol, scoring the latest `40` closed 32-candle windows per symbol
- **Endpoint Fallback Order** (`KLINE_HOSTS` in `common.py`):
  1. `https://data-api.binance.vision/api/v3/klines` (primary public market-data mirror, avoids US runner HTTP 451 blocks)
  2. `https://api.binance.com/api/v3/klines`
  3. `https://api.binance.us/api/v3/klines`
- No Binance API key or authentication is required.

---

## Training & ONNX Export

To retrain the model and regenerate the ONNX graph, scaler, and OOS backtest metrics locally (or in Colab/Kaggle):

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install full training dependencies (PyTorch + ONNX + inference stack)
pip install -r requirements-train.txt

# 3. Fetch Binance 15m data, train CandleQuantNet, evaluate OOS, and export ONNX
python train_and_export.py
```

### Generated Artifacts (`docs/`)

| File | Purpose |
| :--- | :--- |
| `docs/quant_model.onnx` | Exported ONNX computation graph (`input`: `features`, `outputs`: `action_logits`, `vol_pred`) |
| `docs/quant_model.onnx.data` | External tensor weights file referenced by `quant_model.onnx` (must remain alongside `.onnx`) |
| `docs/scaler.json` | Train-only feature means (`mu`) and standard deviations (`sd`) used at inference time |
| `docs/backtest_metrics.json` | Held-out `BTCUSDT` OOS metrics and trailing 120-candle equity curve |

### Included OOS Snapshot (`docs/backtest_metrics.json`)

The currently committed artifacts reflect a real run of `train_and_export.py` on `212` held-out `BTCUSDT` 15-minute candles (`fee_bps = 10.0`):

- **OOS Net Return**: `-5.12%` (vs. **Buy & Hold**: `-0.82%`)
- **OOS Max Drawdown**: `-4.72%`
- **OOS Annualized Sharpe**: `-29.04`

These metrics are preserved verbatim without cherry-picking to reflect actual out-of-sample model behavior on a small ~10-day dataset.

---

## Live Inference

To run inference locally using only the lightweight runtime dependencies (no PyTorch required):

```bash
pip install -r requirements.txt
python run_live.py
```

This loads `docs/quant_model.onnx` (+ `docs/quant_model.onnx.data`), `docs/scaler.json`, and `docs/backtest_metrics.json`, fetches the latest 150 15-minute candles for `BTCUSDT`, `ETHUSDT`, and `SOLUSDT`, and writes `docs/live_state.json`.

---

## GitHub Actions Automation

Live inference is automated in [`.github/workflows/live_inference.yml`](.github/workflows/live_inference.yml):

- **Schedule**: `cron: '*/15 * * * *'` (runs every 15 minutes) + manual `workflow_dispatch` trigger.
- **Permissions**: `contents: write` (allows pushing updated `docs/live_state.json` commits back to `main`).
- **Concurrency**: `group: live-inference` with `cancel-in-progress: false` to prevent overlapping commits.
- **Lightweight Environment**: Installs only `requirements.txt` (`numpy`, `pandas`, `requests`, `onnxruntime`) on Python `3.11` with pip caching.
- **Auto-Commit**: Stages `docs/live_state.json` and pushes only when changes exist (`git pull --rebase origin main && git push`).

> **Setup Note:** Ensure **Settings → Actions → General → Workflow permissions** is set to **Read and write permissions** in your repository settings.

---

## GitHub Pages Dashboard Deployment

The terminal frontend lives in [`docs/index.html`](docs/index.html) and loads `./live_state.json` via a relative path alongside live Binance REST/WebSocket feeds.

To enable the live dashboard on GitHub:

1. Open your repository on GitHub and go to **Settings → Pages**.
2. Under **Build and deployment → Source**, select **Deploy from a branch**.
3. Choose branch **`main`** and folder **`/docs`**, then click **Save**.
4. Once built, your terminal will be live at `https://<your-username>.github.io/chronopulse-quant/`.

To preview locally:

```bash
python -m http.server 8000 --directory docs
# Open http://localhost:8000 in your browser
```

---

## Repository Structure

```text
chronopulse-quant/
├── .github/
│   └── workflows/
│       └── live_inference.yml     # 15-min scheduled ONNX inference workflow
├── docs/
│   ├── backtest_metrics.json      # Held-out BTC OOS metrics & equity curve
│   ├── index.html                 # Static GitHub Pages quant terminal UI
│   ├── live_state.json            # Latest multi-asset signals & 40-candle history
│   ├── quant_model.onnx           # Exported ONNX graph
│   ├── quant_model.onnx.data      # External ONNX model weights
│   └── scaler.json                # Train-only z-score normalization stats
├── .gitignore                     # Excludes caches, venvs, local scratch files
├── common.py                      # Shared Binance client, feature builder & softmax
├── README.md                      # Project documentation
├── requirements-train.txt         # PyTorch + ONNX training/export dependencies
├── requirements.txt               # Lightweight inference-only dependencies
├── run_live.py                    # ONNX Runtime live inference & JSON writer
└── train_and_export.py            # Model definition, training, OOS eval & ONNX export
```

---

## Limitations & Future Improvements

### Current Limitations
- **Small Sample Window**: `fetch_klines(..., limit=1000)` captures ~10.4 days of 15-minute candles (~212 OOS candles), which is too short to capture diverse volatility regimes or achieve statistical significance—as reflected by the negative OOS Sharpe in the current snapshot.
- **GitHub Actions Cron Jitter & Inactivity**: Free-tier GitHub Actions `schedule` triggers can experience queue delays during peak UTC minutes, and GitHub automatically disables scheduled workflows after 60 days of repository inactivity.
- **Simple Backtest Simulator**: Evaluates discrete `argmax` signals (`-1`, `0`, `+1`) without probability thresholding, volatility-targeted position sizing, slippage modeling, or funding/borrow costs.

### Future Improvements
- Paginated historical ingestion (months/years of 15m data) with purged walk-forward cross-validation.
- Confidence-gated execution and inverse-volatility sizing using `vol_pred`.
- Additional microstructure features (multi-horizon realized volatility ratios, funding rates, open interest).
- Automated model retraining & drift monitoring pipeline.
