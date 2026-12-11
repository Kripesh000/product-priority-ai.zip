# Product Priority AI

An explainable AI framework for product feature prioritization using customer
feedback, product analytics, and business objectives. Senior Seminar
(CSCI 411-412) project, Fisk University.

## Status: Week 7 / Midterm

## What's implemented AND verified in this sandbox (no network access)

- `src/preprocessing/clean.py` - load/clean raw feedback text
- `src/preprocessing/kaggle_adapter.py` - column-mapping for two real Kaggle
  review-dataset schemas (Datafiniti Amazon reviews, Kaggle Amazon Fine Food
  Reviews), with schema detection and validation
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
  script to print its output twice on a single run
- `tests/` - **53 passing tests** (up from 25), `pytest -v`

## What's implemented but NOT verified running (no network in this sandbox)

- `TransformerSentimentScorer`'s real transformer path (only the fallback
  path has actually executed here)
- `explain_ai_shap` (only the ImportError-fallback path has actually
  executed here)
- `streamlit_app.py` - written, syntax-checked, but never actually run
  (streamlit isn't installed in this sandbox)
- `.github/workflows/tests.yml` - valid YAML, but no GitHub Actions run has
  actually happened yet (that requires pushing to GitHub)

## What's still simulated / placeholder

- `data/sample/sample_feedback.csv` is still the 20-row hand-written sample.
  The Kaggle adapter is ready, but no real dataset has been downloaded and
  run through it yet.
- Business-impact, effort, and the AI scorer's synthetic training labels are
  disclosed placeholders, not real data.

## Setup

```bash
pip install -r requirements.txt
python ingest.py
python run_demo.py
pytest -v                         # 53 tests
streamlit run streamlit_app.py    # untested in this sandbox -- try it and report back
```

## Next steps

1. Download a real Kaggle dataset and run it through `kaggle_adapter.py` end-to-end.
2. Install `transformers`/`torch` on a machine with internet and verify the
   real sentiment-model path (not just its fallback).
3. Install `shap` and verify `explain_ai_shap` actually runs and produces
   sane attributions.
4. Run `streamlit run streamlit_app.py` for the first time and fix whatever
   that surfaces.
5. Wire up GitHub Actions by pushing `.github/workflows/tests.yml` and
   confirming a real CI run goes green.
