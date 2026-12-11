# Product Priority AI

An explainable AI framework for product feature prioritization using customer
feedback, product analytics, and business objectives. Senior Seminar
(CSCI 411-412) project, Fisk University.

<<<<<<< HEAD
## Status: in progress (Progress Report 2 / Weeks 5-6)

## What's implemented

- `src/preprocessing/clean.py` - load and clean raw feedback text
- `src/nlp/theming.py` - TF-IDF + KMeans clustering into candidate themes
- `src/nlp/sentiment.py` - lexicon-based baseline sentiment scorer (placeholder,
  see Limitations)
- `src/persistence/db.py` + `ingest.py` - idempotent ETL into a normalized
  SQLite schema (`raw_feedback`, `scoring_runs`, `clusters`,
  `feature_candidates`, `scores`, `explanations`)
- `src/scoring/rice.py`, `weighted.py` - traditional scoring methods
- `src/scoring/ai_scorer.py` - linear regression AI scorer trained on a small,
  self-labeled reference set (placeholder, see Limitations)
- `src/scoring/hybrid.py` - calibrated blend of Weighted + AI scores
- `src/scoring/correlation.py` - 4-way Spearman rank correlation + top-K
  disagreement diagnostics
- `src/explain/explainer.py` - exact-term decomposition for RICE/Weighted/
  Hybrid, leave-one-out perturbation attribution for the AI scorer, and
  representative-quote extraction
- `run_demo.py` - runs the full pipeline end-to-end
- `tests/` - 25 passing unit tests (`unittest`, stdlib only)

## What's simulated / not yet real (disclosed, not hidden)

- `data/sample/sample_feedback.csv` is still a 20-row hand-written placeholder.
  The real dataset (e.g. Kaggle's Consumer Reviews of Amazon Products) has not
  been downloaded — this dev sandbox has no network access.
- Sentiment scoring is still the lexicon baseline, not a pretrained
  transformer (same network constraint; swapping the model in is a one-file
  change, see Next Steps).
- The AI scorer's training labels (`REFERENCE_LABELS` in `ai_scorer.py`) are
  self-assigned approximations of PM judgment, not from a real user study —
  and with only 5 labeled examples against 4 input features, the fitted
  regression is close to an exact fit and its coefficients are unstable (see
  Challenges in Progress Report 2).
- The AI scorer's explanations use leave-one-out perturbation, not real SHAP
  — the `shap` package could not be installed in this sandbox (no network).
- No Streamlit dashboard yet (`streamlit` could not be installed either);
  this remains a Next Steps milestone.
=======
## Status: in progress (early build)

This repository currently contains the **data preprocessing, theme
extraction, baseline sentiment scoring, and both traditional scoring
methods (RICE and Weighted Scoring)**, running end-to-end on a small
placeholder feedback sample. It does **not** yet include the real dataset,
a pretrained NLP model, the AI-based/hybrid scoring method, or the
dashboard — those are the next steps (see below).

## What's implemented

- `src/preprocessing/clean.py` — loads and cleans raw feedback text
- `src/nlp/theming.py` — TF-IDF + KMeans clustering to group feedback into
  candidate feature themes
- `src/nlp/sentiment.py` — lexicon-based baseline sentiment scorer
  (placeholder until a pretrained transformer model is integrated)
- `src/scoring/rice.py` — RICE scoring formula
- `src/scoring/weighted.py` — weighted-scoring formula
- `run_demo.py` — runs the full pipeline end-to-end on `data/sample/sample_feedback.csv`
- `tests/` — unit tests (9 passing) using Python's built-in `unittest`

## What's simulated (not yet real)

- `data/sample/sample_feedback.csv` is a **hand-written 20-row placeholder**
  used to build and test the pipeline. The real dataset (a public product-review
  dataset such as Kaggle's Consumer Reviews of Amazon Products) has not been
  downloaded yet.
- Business-impact, effort, and confidence values in `run_demo.py` are
  **simulated placeholders**, not real business input, as disclosed in the
  project proposal.
- Sentiment scoring is a small hand-built word list, not yet a pretrained
  model.
>>>>>>> origin/main

## Setup

```bash
pip install -r requirements.txt
<<<<<<< HEAD
python ingest.py        # idempotent ETL into SQLite
python run_demo.py       # full pipeline + 4-way scoring + explanations
python -m unittest discover -s tests -v   # 25 tests
=======
python run_demo.py
python -m unittest discover -s tests -v
>>>>>>> origin/main
```

## Next steps

<<<<<<< HEAD
1. Download the real public feedback dataset and replace the placeholder CSV.
2. Replace the lexicon sentiment baseline with a pretrained transformer
   (`distilbert-base-uncased-finetuned-sst-2-english` or
   `cardiffnlp/twitter-roberta-base-sentiment-latest`), benchmarked against
   the current baseline.
3. Expand the AI scorer's reference-label set well beyond 5 examples to fix
   the near-exact-fit / unstable-coefficient issue.
4. Swap perturbation attribution for real SHAP once installable.
5. Build the Streamlit dashboard (`app.py`) reading from SQLite, with
   Hybrid/Weighted alpha sliders and per-feature explanation drill-down.
=======
1. Download and integrate the real public feedback dataset.
2. Replace the lexicon sentiment baseline with a pretrained transformer model.
3. Implement the AI-based scoring method (combining NLP signals + business
   inputs) and the explanation generator.
4. Implement the hybrid scoring method.
5. Build the Streamlit dashboard.
>>>>>>> origin/main
