"""
app.py
------
Streamlit web application for the AI spread-trading recommender.

Run:
    streamlit run app.py
"""

import streamlit as st

from src.backtest import run_backtest
from src.forecaster import DEFAULT_MODEL, MODEL_PRESETS, build_forecaster
from src.peer_finder import load_universe
from src.pipeline import run_pipeline
from src.visualize import (
    equity_chart,
    normalized_price_chart,
    pair_ranking_chart,
    zscore_forecast_chart,
)

st.set_page_config(
    page_title="Spread AI - Pair Trading Recommender", page_icon="📈", layout="wide"
)

# Badge colors for each action
ACTION_COLORS = {
    "BUY": "#16a34a",
    "SELL": "#dc2626",
    "HOLD": "#6b7280",
    "WATCH": "#d97706",
}


# ---------------------------------------------------------------------------
# Cached resources: the model is loaded once per server, results are cached per input
# ---------------------------------------------------------------------------
@st.cache_resource(
    show_spinner="Loading Chronos model (first run downloads the weights)..."
)
def get_forecaster(model_name: str):
    """Load and keep one forecaster instance per model name."""
    forecaster = build_forecaster(model_name)
    if hasattr(forecaster, "load"):
        forecaster.load()
    return forecaster


@st.cache_data(
    ttl=900, show_spinner="Downloading prices and running the AI pipeline..."
)
def get_result(
    ticker: str, peer: str, model_name: str, horizon: int, entry_z: float, offline: bool
):
    """Run the pipeline (cached for 15 minutes for the same inputs)."""
    return run_pipeline(
        ticker,
        peer=peer or None,
        horizon=horizon,
        entry_z=entry_z,
        offline=offline,
        forecaster=get_forecaster(model_name),
    )


# ---------------------------------------------------------------------------
# Sidebar: user inputs
# ---------------------------------------------------------------------------
universe = load_universe()
all_tickers = sorted(
    {
        t
        for industries in universe.values()
        for tickers in industries.values()
        for t in tickers
    }
)

with st.sidebar:
    st.header("Settings")
    ticker = st.selectbox("Your stock", all_tickers, index=all_tickers.index("NVDA"))
    custom_ticker = st.text_input("...or type any US ticker", "").strip().upper()
    peer = st.text_input("Force a peer (optional)", "").strip().upper()
    model_options = list(MODEL_PRESETS) + ["baseline-ar1"]
    model_name = st.selectbox(
        "Forecast model", model_options, index=model_options.index(DEFAULT_MODEL)
    )
    horizon = st.slider("Forecast horizon (hourly bars)", 3, 21, 7)
    entry_z = st.slider("Entry z-score threshold", 1.0, 3.0, 2.0, 0.1)
    offline = st.toggle("Offline mode (cached data)", value=False)
    show_backtest = st.toggle("Run backtest", value=False)
    run_clicked = st.button("Analyze", type="primary", width="stretch")

st.title("📈 Spread AI")
st.caption(
    "Pair-trading recommendations from the last month of hourly prices + Amazon Chronos-Bolt forecasts. "
    "Educational project - NOT financial advice."
)

if not run_clicked:
    st.info("Choose a stock in the sidebar and press **Analyze**.")
    st.stop()

# ---------------------------------------------------------------------------
# Run the pipeline
# ---------------------------------------------------------------------------
selected_ticker = custom_ticker or ticker
try:
    result = get_result(selected_ticker, peer, model_name, horizon, entry_z, offline)
except Exception as error:  # show any data / model problem to the user
    st.error(f"Could not analyze {selected_ticker}: {error}")
    st.stop()

analysis, recommendation, forecast = (
    result.analysis,
    result.recommendation,
    result.forecast,
)

# ---- Block 1: recommendation card ----
badge_color = ACTION_COLORS.get(recommendation.action_a, "#6b7280")
st.markdown(
    f"<div style='padding:18px;border-radius:12px;border:2px solid {badge_color}'>"
    f"<span style='font-size:30px;font-weight:700;color:{badge_color}'>{recommendation.headline()}</span>"
    f"<br><span style='font-size:15px'>{recommendation.reason}</span></div>",
    unsafe_allow_html=True,
)

metric_columns = st.columns(5)
metric_columns[0].metric(
    "Peer",
    analysis.ticker_b,
    help=f"{result.peer_group.industry} / {result.peer_group.sector}",
)
metric_columns[1].metric(
    "Current z-score",
    f"{analysis.current_z:+.2f}",
    help="How far the current spread is from its historical average, measured in standard deviations. "
    "Positive values are above average, and negative values are below.",
)
metric_columns[2].metric(
    f"Expected z (+{horizon}h)",
    f"{recommendation.expected_z:+.2f}",
    help=f"The model's median forecast for the spread {horizon} hourly bars from now, "
    "expressed on the same scale as the current z-score.",
)
metric_columns[3].metric(
    "P(revert)",
    f"{recommendation.revert_probability:.0%}",
    help=f"If the spread is above average now, this estimates the chance it will be lower "
    f"{horizon} hourly bars from now. If it is below average now, this estimates the chance "
    "it will be higher.",
)
metric_columns[4].metric(
    "Confidence",
    recommendation.confidence,
    help="High, Medium, or Low indicates the strength of a trade signal based on the "
    "pair's cointegration test and P(revert). A dash means there is no trade signal to rate.",
)

# ---- Block 2: charts ----
fig = zscore_forecast_chart(analysis, forecast, entry_z)

fig.update_traces(marker_size=3, selector=dict(type="scatter"))
fig.update_traces(
    line_color="#67D5FF",
    line_width=2,
    selector=dict(name="z-score"),
)

st.plotly_chart(fig, width="stretch")

chart_left, chart_right = st.columns(2)
chart_left.plotly_chart(
    normalized_price_chart(result.prices, analysis.ticker_a, analysis.ticker_b),
    width="stretch",
)
chart_right.plotly_chart(pair_ranking_chart(result.pair_table), width="stretch")

# ---- Block 3: details ----
with st.expander("Pair statistics"):
    st.dataframe(
        result.pair_table,
        width="stretch",
        column_config={
            "peer": st.column_config.Column(),
            "correlation": st.column_config.Column(
                help="Ranges from -1 to +1. Values near +1 indicate that the two series tend to move together."
            ),
            "coint_pvalue": st.column_config.Column(
                help="P-value from the cointegration test. Smaller values give stronger evidence of a stable long-run relationship."
            ),
            "hedge_ratio": st.column_config.Column(
                help="Estimated weight of the peer stock used to calculate the spread."
            ),
            "half_life": st.column_config.Column(
                help="Estimated number of hourly bars for the spread's distance from its mean to shrink by half."
            ),
            "score": st.column_config.Column(
                help="Score used to rank candidate peers. Higher scores rank first."
            ),
        },
    )
    st.write(
        f"Hedge ratio β = {analysis.hedge_ratio:.3f}, half-life = {analysis.half_life:.1f} bars, "
        f"{len(result.prices)} hourly bars used."
    )
with st.expander("Raw Chronos quantile forecast (spread units)"):
    st.dataframe(forecast.quantiles.round(5), width="stretch")

# ---- Block 4: optional backtest ----
if show_backtest:
    with st.spinner("Running walk-forward backtest..."):
        plain_result = run_backtest(result.prices, analysis.ticker_a, analysis.ticker_b)
        ai_result = run_backtest(
            result.prices,
            analysis.ticker_a,
            analysis.ticker_b,
            forecaster=get_forecaster(model_name),
        )
    st.subheader("Backtest")
    st.plotly_chart(
        equity_chart(
            [plain_result.equity_curve, ai_result.equity_curve],
            [plain_result.strategy_name, ai_result.strategy_name],
        ),
        width="stretch",
    )
    backtest_columns = st.columns(2)
    for column, backtest in zip(backtest_columns, [plain_result, ai_result]):
        column.markdown(
            f"**{backtest.strategy_name}** — trades: {backtest.num_trades}, "
            f"win rate: {backtest.win_rate:.0%}, total log return: {backtest.total_return:+.4f}"
        )
