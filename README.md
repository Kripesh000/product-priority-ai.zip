# Product Priority AI

An explainable AI framework for product feature prioritization using customer
feedback, product analytics, and business objectives. Senior Seminar
(CSCI 411-412) project, Fisk University.

## Status: Weeks 8-9

## What's implemented AND verified in this sandbox (no network access to Kaggle/Hugging Face)

- **Real data through the full pipeline for the first time.** 150 real
  Google Play reviews of Telegram (sampled from the public
  `sealuzh/user_quality` GitHub repo, see `data/real/README.md`) were
  cloned via `git clone` (this sandbox can reach `github.com` even though
  it cannot reach `kaggle.com`/`huggingface.co`/`pypi.org` directly),
  normalized through a new `sealuzh_app_reviews` adapter, and run end-to-end
  through cleaning -> clustering -> sentiment -> all 4 scoring methods ->
  SQLite persistence -> rank correlation -> explanations
  (`run_real_data_demo.py`). Independently verified via a direct SQLite
  query: `raw_feedback=149, scoring_runs=1, clusters=5,
  feature_candidates=5, scores=20`.
- Running this real dataset through the pipeline surfaced and fixed **three
  real bugs that the 20-row placeholder had never triggered**: `review_id`
  was declared `INTEGER PRIMARY KEY` in SQLite but real datasets commonly
  use string/UUID IDs; `explain_ai_perturbation` crashed under pandas 2.x
  when a row's feature values all happened to be whole numbers (int64
  Series rejecting a float mean); and `clean_text()` in
  `src/preprocessing/clean.py` had an accidental duplicated function body
  (harmless but dead code). All three are fixed and covered by the test
  suite.
- `src/preprocessing/clean.py` - load/clean raw feedback text
- `src/preprocessing/kaggle_adapter.py` - column-mapping for three review
  schemas: Datafiniti Amazon reviews and Kaggle Amazon Fine Food Reviews
  (still synthetic-tested only), and `sealuzh_app_reviews` (now run against
  150 real rows, see above)
- `src/nlp/theming.py` - TF-IDF + KMeans clustering
- `src/nlp/sentiment.py` - lexicon baseline + `TransformerSentimentScorer`
  wrapper (falls back to the lexicon when `transformers`/`torch` aren't
  installed, which is the case in this sandbox)
- `src/persistence/db.py` + `ingest.py` - idempotent ETL into a normalized
  SQLite schema; `run_demo.py` now actually writes into `clusters`,
  `feature_candidates`, and `scores` (previously these tables existed but
  nothing wrote to them -- fixed this week)
- `src/scoring/rice.py`, `weighted.py` - traditional scoring methods
- `src/scoring/ai_scorer.py` - LinearRegression AI scorer, now trained on 5
  real self-labeled examples + 25 deterministic synthetic weak-supervision
  examples (up from 5 total), which fixes the sign-instability problem
  flagged in Progress Report 2 -- verified by a direct regression test
  (`test_coefficient_signs_are_sane_with_expanded_training_set`)
- `src/scoring/hybrid.py` - calibrated Weighted/AI blend
- `src/scoring/correlation.py` - 4-way Spearman rank correlation + disagreement
- `src/explain/explainer.py` - exact-term decomposition (RICE/Weighted/Hybrid),
  perturbation attribution (AI), and an optional `shap.LinearExplainer` path
  that falls back to perturbation when `shap` isn't installed
- `run_demo.py` - fixed a corrupted/duplicated tail that was causing the
  script to print its output twice on a single run (Week 7); now also
  parameterized (`csv_path`/`db_path`) so `run_real_data_demo.py` can reuse
  the exact same pipeline against a different dataset without touching the
  placeholder demo's own database
- `streamlit_app.py` - simplified a convoluted, partly-dead fallback
  expression in the ranking table display (it referenced an undefined
  `candidates` variable inside a short-circuited branch that never actually
  ran, but was needlessly fragile); still unrun end-to-end, see below
- `tests/` - **57 passing tests** (up from 53), `pytest -v`

## What's implemented but NOT verified running (no network in this sandbox)

- `TransformerSentimentScorer`'s real transformer path (only the fallback
  path has actually executed here)
- `explain_ai_shap` (only the ImportError-fallback path has actually
  executed here)
- `streamlit_app.py` - written, syntax-checked, cleaned up this round, but
  never actually launched (streamlit isn't installed in this sandbox)
- `.github/workflows/tests.yml` - valid YAML, but no GitHub Actions run has
  actually happened yet (that requires pushing to GitHub)
- The `datafiniti_amazon` / `kaggle_amazon_fine_food` adapters are still
  synthetic-tested only -- only `sealuzh_app_reviews` has real data behind it

## What's still simulated / placeholder

- `data/sample/sample_feedback.csv` (the original 20-row hand-written
  sample) is unchanged and still used by the default `run_demo.py` --
  `run_real_data_demo.py` is the new, separate real-data path, writing to
  its own `data/real_run.db` rather than replacing the placeholder.
- Business-impact, effort, and the AI scorer's synthetic training labels are
  still disclosed placeholders, not real data, in both the placeholder and
  real-data runs -- only the feedback text and star ratings are real so far.

## Setup

```bash
pip install -r requirements.txt
python ingest.py
python run_demo.py                     # placeholder 20-row demo
python run_real_data_demo.py           # real 150-row Telegram review demo
pytest -v                              # 57 tests
streamlit run streamlit_app.py         # untested in this sandbox -- try it and report back
```

## Next steps

1. Run the two still-synthetic-tested adapters (`datafiniti_amazon`,
   `kaggle_amazon_fine_food`) against their real Kaggle files -- needs a
   machine that can reach kaggle.com, or a manually downloaded CSV.
2. Install `transformers`/`torch` on a machine with internet and verify the
   real sentiment-model path (not just its fallback).
3. Install `shap` and verify `explain_ai_shap` actually runs and produces
   sane attributions.
4. Run `streamlit run streamlit_app.py` for the first time and fix whatever
   that surfaces.
5. Wire up GitHub Actions by pushing `.github/workflows/tests.yml` and
   confirming a real CI run goes green.
6. Pull a larger and/or less positively-skewed real sample so
   `sentiment_severity` has more real negative signal to work with (see
   `data/real/README.md`'s known limitation).
