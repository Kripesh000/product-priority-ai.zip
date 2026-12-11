# Product Priority AI

An explainable AI framework for product feature prioritization using customer
feedback, product analytics, and business objectives. Senior Seminar
(CSCI 411-412) project, Fisk University.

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

## Setup

```bash
pip install -r requirements.txt
python ingest.py        # idempotent ETL into SQLite
python run_demo.py       # full pipeline + 4-way scoring + explanations
python -m unittest discover -s tests -v   # 25 tests
```

## Next steps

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
