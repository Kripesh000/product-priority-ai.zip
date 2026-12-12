# Video demonstration: status and walkthrough package (Weeks 10-12)

**No video file has been recorded.** This dev sandbox cannot run `streamlit`
(no network access to install it, confirmed again this round), so there is
no live dashboard to screen-record from here, and no other tool in this
environment that can produce a playable screen-recording of a GUI that
cannot be launched in the first place. This limitation is stated plainly
rather than substituting a slide deck or a fabricated claim of a recording.

**What this is instead:** a complete, timed walkthrough script against the
*actual* current application, so recording it is a mechanical step on a
machine with `streamlit`/`transformers`/`shap` installed (or even just
`streamlit`, since the rest of the pipeline already runs in this sandbox) --
not a research or writing task.

## Before recording

```bash
pip install -r requirements.txt
python run_demo.py              # populates data/product_priority.db
python run_real_data_demo.py    # populates data/real_run.db
streamlit run streamlit_app.py
```

## Walkthrough (target 6-8 minutes)

**Part 1 - Introduction (~1 min)**
State the project goal: an explainable AI framework that scores customer-
feedback-derived feature candidates four ways (RICE, Weighted, AI, Hybrid)
and explains every ranking, and the research question: can this produce
better, more consistent priorities than traditional methods alone.

**Part 2 - Real-data ingestion (~1 min)**
In the sidebar, switch the "Dataset" radio between the placeholder and the
real Telegram dataset. Point out the dataset-statistics metrics (themes,
total rows, mean sentiment) changing between the two, and mention that a
real Kaggle dataset could not be added this round -- show the "Known
limitations" expander, which states exactly why (kaggle.com blocked by
this session's network policy, no credentials configured).

**Part 3 - NLP and clustering (~1 min)**
Show the sentiment-distribution bar chart. Open `docs/clustering_reproducibility.png`
and explain the three bars: perfect stability under identical conditions,
and the drop in agreement (ARI as low as 0.24) from row-order alone --
the likely explanation for the Progress-Report-2-era cross-environment
clustering difference.

**Part 4 - Four scoring methods (~1 min)**
Show the 4-way ranking table. Move the Hybrid alpha slider end to end and
point out which theme's priority is robust to alpha (photo-upload stays
#1 throughout) versus which pair's order flips (dark mode vs. offline
mode, depending on alpha) -- reference `docs/hybrid_alpha_sensitivity.png`.

**Part 5 - Explainability: dark mode vs. photo upload (~1-2 min)**
Select each theme in the drill-down and read its RICE/Weighted/Hybrid/AI
explanation lines aloud. Make the point from Progress Report 4's case
study: RICE favors dark mode because its effort is low (1) despite modest
reach/impact; Hybrid/Weighted/AI favor the photo-upload crash because its
business_impact and sentiment_severity are much higher, even though its
effort is high (8). State explicitly that which ranking is "right" depends
on product strategy (breadth of engagement vs. fixing a severe failure),
not on which number is bigger.

**Part 6 - Evaluation (~1-2 min)**
Show the "AI scorer: real-label generalization" panel and read the warning
message if it appears: on leave-one-out evaluation across the 5 real
reference labels, the AI scorer's error is currently *higher* than the
simple Weighted-scoring baseline, despite Week 7's coefficient-sign fix.
Show the "Ranking-quality evaluation" table and state plainly that the
reference ranking behind it is one person's documented judgment call, not
an independent study -- so these numbers measure agreement with that
opinion, not proof that any method is "better."

**Part 7 - Dashboard and conclusion (~1 min)**
Scroll through the Known Limitations panel one more time as a summary
slide, and state the two still-actually-blocked items plainly: no real
Kaggle dataset, and no verified transformer/SHAP execution (both need
network access this sandbox doesn't have).

## What to do with the recording

Save the raw screen recording (e.g. via OBS, QuickTime, or the OS's built-in
screen recorder) as a .mp4 and submit it alongside Progress Report 4, per
the assignment's video-demonstration requirement.
