# A recurring defect pattern, tracked across three reporting periods

Three separate times now, a file in this project has turned up with a
chunk of its own code accidentally duplicated -- a repeated docstring, a
repeated dict key, or a repeated function body, always functionally
harmless (idempotent) but a real code-quality defect each time:

1. **Week 7**: `run_demo.py` had two copies of its module docstring, two
   definitions of `build_candidate_features`, duplicate `random.seed(42)`
   calls, and a corrupted tail inside `main()` that re-ran clustering and
   printing a second time -- this is what caused the duplicated terminal
   output pasted into Progress Report 2's evidence section.
2. **Weeks 8-9**: `src/preprocessing/clean.py`'s `clean_text()` had its
   entire function body duplicated back-to-back.
3. **Weeks 10-12**: `src/scoring/weighted.py` had a duplicated module
   docstring, a duplicated `"effort"` key in `DEFAULT_WEIGHTS`, and a
   duplicated function body in `score_features()`. `src/nlp/theming.py`
   had one duplicated line (`n_clusters = min(n_clusters, len(df))`).

All instances are now fixed, and a repo-wide scan for the same signature
(repeated triple-quoted docstrings) found no further occurrences as of
this report.

## Why this is worth tracking rather than just silently fixing again

Three occurrences of the exact same shape of defect, in a project with one
author, is a pattern worth naming rather than treating as three unrelated
one-off mistakes. The most likely explanation is that patches were applied
by concatenating a new version of a file onto an old one (e.g. a manual
copy-paste merge, or an automated patch tool appending rather than
replacing) rather than a clean diff/patch application. This is a process
observation, not something this report can fully diagnose without seeing
how each patch was actually applied on the student's own machine -- noted
here as a real, disclosed finding rather than guessed at further.

## What was verified after each fix

Each fix was followed by a full test-suite run (`pytest -v`) and, for
`run_demo.py` specifically, a direct `grep` check that single-pass output
markers now appear exactly once. No behavioral regressions were found.
