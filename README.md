# 📈 Spread AI — AI-assisted Pair Trading Recommender

> Pick a US stock. Spread AI finds its closest peer in the same industry, measures how far the pair has
> drifted apart over the **last month of hourly prices**, and asks **Amazon Chronos-Bolt**, a pre-trained
> time-series foundation model, whether the gap is likely to close. The answer is a simple
> **BUY / SELL / HOLD** recommendation.

<!-- TODO(team): record the Streamlit demo and save it as assets/demo.gif -->
![demo](assets/demo.gif)

> ⚠️ Educational project for EF2039. **This is not financial advice.**

---

## 1. Idea

**Spread (pair) trading** relies on the idea that two similar companies (e.g. NVDA and AMD) usually move together.
When their price ratio becomes unusually wide, one stock is *relatively* expensive and the other one *relatively* cheap.
A spread trader sells the expensive one, buys the cheap one, and profits if the gap closes again.

A purely statistical rule cannot tell whether a wide gap will **close** or keep **widening**.
We add an AI model that forecasts the spread's next hours and only recommends a trade when the forecast confirms a reversion.

## 2. Pipeline

```mermaid
flowchart LR
    U[User selects ticker] --> P[Peer search<br/>same industry / sector]
    P --> D[Hourly prices<br/>last 1 month<br/>yfinance]
    D --> R[Pair ranking<br/>correlation + cointegration]
    R --> S[Spread & z-score<br/>OLS hedge ratio]
    S --> C[Chronos-Bolt<br/>quantile forecast]
    C --> G[Signal rule<br/>z-score + P revert]
    G --> O[BUY / SELL / HOLD<br/>+ charts]
```

| Step | Module | What happens |
|---|---|---|
| 1 | `src/peer_finder.py` | Finds candidates from the same industry (then sector) in `data/sector_tickers.json`; unknown tickers are mapped with yfinance sector metadata |
| 2 | `src/data_loader.py` | Downloads **1 month of 1-hour bars** (~140–150 bars) and caches them in `data/cache/` |
| 3 | `src/peer_finder.py` | Ranks pairs: correlation of hourly returns + Engle-Granger cointegration p-value |
| 4 | `src/spread.py` | `spread = log(A) − β·log(B) − α`, z-score, mean-reversion half-life |
| 5 | `src/forecaster.py` | **Chronos-Bolt** forecasts the spread for the next *h* hours (quantiles 0.1–0.9) |
| 6 | `src/signal_rules.py` | Combines the z-score trigger with the model's reversion probability |
| 7 | `app.py` / `cli.py` | Web app and command-line interface |
| + | `src/backtest.py` | Walk-forward backtest: *z-score only* vs *z-score + Chronos* |

## 3. AI Model: Amazon Chronos-Bolt

| | |
|---|---|
| Source code | https://github.com/amazon-science/chronos-forecasting (Apache-2.0) |
| Pre-trained weights | `amazon/chronos-bolt-{tiny,mini,small,base}`, `amazon/chronos-t5-{tiny,small}` on the HuggingFace Hub |
| Default | `amazon/chronos-bolt-small` (~48M parameters, runs on CPU) |

**Why Chronos-Bolt?** We need a forecaster that (1) works zero-shot on a short series without training on our own data,
(2) gives a probability distribution rather than a single number, and (3) runs fast on a laptop CPU.

| Candidate | Zero-shot | Probabilistic | CPU speed | Setup |
|---|---|---|---|---|
| **Chronos-Bolt** ✅ | yes | 9 quantiles | fast | `pip install chronos-forecasting` |
| Chronos (T5) | yes | sampled paths | slow (autoregressive sampling) | same package |
| Google TimesFM | yes | quantiles | medium | heavier dependencies |
| ARIMA / AR(1) | fit per series | Gaussian | very fast | baseline only (no AI) |

### Input / output

| | Shape | Meaning |
|---|---|---|
| Input `context` | `(batch, T)` float32 | spread history, T ≈ 140–150 hourly bars (NaN allowed) |
| Output `quantile_preds` | `(batch, 9, 64)` | 9 quantiles (0.1 … 0.9) for up to 64 future steps |
| `predict_quantiles()` | `(batch, h, 9)` and `(batch, h)` | quantiles and median for the requested horizon *h* |

### How inference works (Chronos-Bolt)

1. **Instance normalization**: the series is standardized with its own mean and standard deviation.
2. **Patching**: the series is cut into patches of 16 values. Each patch plus its missing-value mask is embedded as one input token, and a `[REG]` token is appended.
3. **T5 encoder**: builds a representation of the whole context.
4. **One decoder step + residual MLP head**: outputs 9 quantiles × 64 steps **directly**, without autoregressive sampling.
5. **Inverse normalization**: converts the predictions back to spread units.

The original Chronos (T5) instead divides by the mean absolute value, **quantizes values into 4096 tokens**, and samples
future tokens like a language model. See `notebooks/model_analysis.ipynb` for a step-by-step trace of both.

## 4. Trading rule

Let *z* be the current spread z-score and *P(revert)* the probability, read from the forecast quantiles at the horizon,
that the spread moves back toward its mean.

| Condition | Recommendation |
|---|---|
| z ≥ +2 and P(revert) ≥ 60% | **SELL A / BUY B** (A is relatively expensive) |
| z ≤ −2 and P(revert) ≥ 60% | **BUY A / SELL B** (A is relatively cheap) |
| \|z\| ≥ 2 but P(revert) < 60% | HOLD (the model does not confirm) |
| 1 ≤ \|z\| < 2 | WATCH |
| otherwise | HOLD |

Confidence is **High** when P(revert) ≥ 75% and the pair is cointegrated (p < 0.05).

## 5. Installation

```bash
git clone https://github.com/<your-account>/stock-spread-ai.git
cd stock-spread-ai

# Option A: conda
conda env create -f environment.yml
conda activate spreadai

# Option B: pip
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Developed and tested with Python 3.13 (3.10 or newer should work). A GPU is **not** required. The model weights (about 200 MB for `bolt-small`) download automatically on first use.

## 6. Usage

### Web app
```bash
streamlit run app.py
```
Choose a stock in the sidebar and press **Analyze**.

### Command line
```bash
python cli.py --ticker NVDA                          # automatic peer search
python cli.py --ticker KO --peer PEP --horizon 7     # fixed pair
python cli.py --ticker NVDA --model bolt-tiny --backtest
```

| Option | Default | Description |
|---|---|---|
| `--ticker` | (required) | US stock ticker |
| `--peer` | auto | force a specific peer |
| `--model` | `bolt-small` | `bolt-tiny/mini/small/base`, `t5-tiny/small`, `baseline-ar1`, `baseline-last_value` |
| `--horizon` | 7 | forecast horizon in hourly bars (7 ≈ 1 trading day) |
| `--entry-z` | 2.0 | z-score threshold |
| `--offline` | off | use cached data only |
| `--backtest` | off | also run the walk-forward backtest |

### Offline demo (no internet during the presentation)
```bash
python scripts/cache_data.py --tickers NVDA KO JPM XOM   # run once while online
python cli.py --ticker NVDA --offline
```

### Model evaluation
```bash
python scripts/evaluate_forecast.py --ticker NVDA --peer AMD \
       --models bolt-tiny bolt-small t5-tiny baseline-ar1 baseline-last_value
```
Reports MAE, 10–90% interval coverage, direction accuracy and inference time for each model.

### Tests
```bash
pytest -q      # offline tests on synthetic data
```

## 7. Project structure

```
stock-spread-ai/
├── app.py                     # Streamlit web app
├── cli.py                     # command-line demo
├── src/
│   ├── data_loader.py         # hourly price download + cache
│   ├── peer_finder.py         # peer search and pair ranking
│   ├── spread.py              # hedge ratio, spread, z-score, half-life
│   ├── forecaster.py          # Chronos / Chronos-Bolt wrapper + baselines
│   ├── signal_rules.py        # BUY / SELL / HOLD rule
│   ├── backtest.py            # walk-forward backtest
│   ├── pipeline.py            # end-to-end pipeline
│   └── visualize.py           # Plotly charts
├── scripts/
│   ├── cache_data.py          # pre-download data for offline demos
│   └── evaluate_forecast.py   # model comparison experiment
├── notebooks/model_analysis.ipynb
├── data/sector_tickers.json   # curated peer universe
├── tests/                     # pytest suite (synthetic data)
├── requirements.txt / environment.yml
└── README.md
```

## 8. Limitations

- One month of hourly data is a short window. Cointegration found in it may not hold later.
- Yahoo Finance data is unofficial and can have gaps or delays.
- The backtest ignores slippage, trading costs and market hours beyond a flat cost per trade.
- Chronos is used zero-shot. It was not fine-tuned on financial spreads.

## 9. Team

| Member | Role | Responsibilities |
|---|---|---|
| Hyein Kim ([@kimhyein20055](https://github.com/kimhyein20055)) | AI Model & Implementation | Model selection (Chronos-Bolt), model integration and inference pipeline, model analysis and evaluation, app development |
| MinyongShin ([@forsourpush](https://github.com/forsourpush)) | Idea & Presentation | Service idea and pair-trading strategy design, peer universe (sector/industry) definition, app interface improvements for readability, demo materials, presentation |

## License & credits

Project code: MIT. Chronos models and code © Amazon, Apache-2.0
([paper](https://arxiv.org/abs/2403.07815), [repository](https://github.com/amazon-science/chronos-forecasting)).
