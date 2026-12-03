# Team tasks (open these as GitHub Issues and close them with your own PRs)

The base pipeline runs end to end. The tasks below are for the team: each one should be done on its own
branch (`feature/...`) and merged through a reviewed Pull Request so the commit history shows the
development process of both members.

## Verification (do first)
- [ ] Create the conda env from `environment.yml` and run `pytest -q`
- [ ] Run `python cli.py --ticker NVDA` with real data and the real Chronos-Bolt weights
- [ ] Run `streamlit run app.py` and try 3–4 tickers from different sectors
- [ ] Run `notebooks/model_analysis.ipynb` and write the "Observations" section with your own numbers

## Model analysis (Model Analysis, 5 pts)
- [ ] Run `scripts/evaluate_forecast.py` on 3+ pairs; make a table: Chronos vs AR(1) vs last value
- [ ] Compare `bolt-tiny` / `bolt-small` / `bolt-base` speed and accuracy
- [ ] Test the effect of the forecast horizon (3, 7, 14 bars) on direction accuracy

## Development ideas (Development, 10 pts): pick a few
- [ ] Tune `entry_z` and `min_revert_probability` with the backtest and document the choice
- [ ] Add a "pair history" table: how often did past signals for this pair work?
- [ ] Add an optional LLM explanation of the recommendation (e.g. OpenAI API with a key from `.env`)
- [ ] Add more tickers / industries to `data/sector_tickers.json`
- [ ] Show market-closed periods correctly in the forecast chart

## Distribution & presentation
- [ ] Run `scripts/cache_data.py` before the presentation for an offline backup demo
- [ ] Record the Streamlit demo as `assets/demo.gif` (e.g. ScreenToGif / Kap) and a CLI GIF
- [ ] Optional: deploy to Streamlit Community Cloud and add the link to the README
- [ ] Fill in the Team table in the README
- [ ] Make the slides yourselves: `EF2039_Proj01_<YourID>_<Name>.pptx`
