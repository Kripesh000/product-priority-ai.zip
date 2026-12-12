# Product Priority AI

An explainable AI framework for product feature prioritization using customer
feedback, product analytics, and business objectives. Senior Seminar
(CSCI 411-412) project, Fisk University.

## Status: Weeks 10-12

## Weeks 10-12 update (read this first)

- **Kaggle integration remains blocked, explicitly.** `kaggle.com` is not
  just unreachable from this dev sandbox -- this round confirmed it is
  explicitly rejected by the sandbox's network proxy policy (HTTP 403,
  "this session's network settings don't allow this host"), and no Kaggle
  API credentials are configured anywhere in this environment. No Kaggle
  dataset has been downloaded. This is the one requirement from the
  Weeks 10-12 assignment that genuinely cannot be completed from inside
  this sandbox; see `docs/kaggle_blocker.md` for exactly what's needed to
  unblock it (Kaggle account + API token on a machine with internet, or a
  manually downloaded CSV).
- Added a real, honest evaluation layer the project didn't have before:
  `src/scoring/ai_eval.py` (leave-one-out evaluation of the AI scorer
  against the 5 real reference labels, with baselines), `src/scoring/ranking_eval.py`
  (NDCG@K, Precision/Recall@K, Kendall's Tau against a manually documented
  reference ranking), and `src/nlp/clustering_eval.py` (Adjusted Rand Index
  stability experiments). All three are disclosed as working with small
  samples and/or non-independent references -- see each module's docstring.
- **Important, previously-unknown result:** on leave-one-out evaluation
  across the 5 real reference labels, the AI scorer's error is *higher*
  than the simple Weighted-scoring baseline's (see
  `docs/ai_scorer_generalization.png`). Week 7's coefficient-sign fix
  resolved the *sign* problem, but does not by itself mean the AI scorer
  generalizes better than a simpler method -- exactly the distinction the
  Weeks 10-12 instructions asked not to blur.
- Found and fixed a third occurrence of the same duplicated-code defect
  pattern independently found in Week 7 (`run_demo.py`) and Weeks 8-9
  (`clean.py`): `src/scoring/weighted.py` had a duplicated module
  docstring, a duplicated dict key, and a duplicated function body.
  `src/nlp/theming.py` had one duplicated line. Both fixed; see
  `docs/duplicated_code_pattern.md`.
- Transformer sentiment, SHAP, and Streamlit remain unexecuted in this
  sandbox for the same reason as every previous report: `transformers`,
  `torch`, `shap`, and `streamlit` cannot be installed here (pypi.org is
  also blocked). Only their disclosed fallback paths have run.
- No video file has been recorded (streamlit can't run here to record from).
  `docs/video_demo_walkthrough.md` is a complete, timed script against the
  actual current application for recording on a machine that can run it.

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
pytest -v                              # 74 tests
streamlit run streamlit_app.py         # untested in this sandbox -- try it and report back, then record docs/video_demo_walkthrough.md
```

## Next steps

1. **Download a real Kaggle dataset** (see `docs/kaggle_blocker.md` for
   exactly why this couldn't happen from this sandbox) and run it through
   `datafiniti_amazon`/`kaggle_amazon_fine_food` -- the one requirement
   still genuinely incomplete.
2. Install `transformers`/`torch` on a machine with internet and verify the
   real sentiment-model path (not just its fallback).
3. Install `shap` and verify `explain_ai_shap` actually runs and produces
   sane attributions.
4. Run `streamlit run streamlit_app.py` for the first time, fix whatever
   that surfaces, and record the walkthrough in `docs/video_demo_walkthrough.md`.
5. Wire up GitHub Actions by pushing `.github/workflows/tests.yml` and
   confirming a real CI run goes green.
6. Collect more than 5 real human-labeled priority judgments for the AI
   scorer -- the leave-one-out evaluation in `docs/ai_scorer_generalization.png`
   shows it currently underperforms the Weighted-scoring baseline, and 5
   labels is too few to fix that with better modeling alone.
7. Pull a larger and/or less positively-skewed real sample so
   `sentiment_severity` has more real negative signal to work with (see
   `data/real/README.md`'s known limitation).
