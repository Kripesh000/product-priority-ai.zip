# Real-data sample (Weeks 8-9)

`telegram_app_reviews_sample.csv` is 150 real Google Play reviews of
Telegram (`org.telegram.messenger`), sampled from the `sealuzh/user_quality`
GitHub repository:

- Source repo: https://github.com/sealuzh/user_quality
- Underlying dataset: Grano, Di Sorbo, Mercaldo, Visaggio, Canfora &
  Panichella, "Software Applications User Reviews", WAMA 2017. This is the
  same corpus Hugging Face's `app_reviews` dataset is built from
  (`sealuzh/app_reviews`) -- real, citable, academically-sourced review
  text, not synthetic or hand-written.
- File used: `csv_files/reviews.csv` (288,065 rows total, columns `id`,
  `package_name`, `review`, `date`, `star`, `version_id`).

## How the sample was drawn

This dev sandbox cannot reach `kaggle.com` or `huggingface.co` directly
(both confirmed connection-rejected), but it CAN reach `github.com` over
git, so the dataset was obtained with a plain:

```
git clone --depth 1 https://github.com/sealuzh/user_quality.git
```

From the 288,065 rows, `org.telegram.messenger` was picked because it has
the most reviews of any package in the file (22,816) and is a recognizable
real product. Candidate rows were filtered to review text length between
15 and 600 characters (to drop empty/placeholder rows and extreme
outliers), then 150 rows were sampled with `random.seed(42)` for
reproducibility. See `run_real_data_demo.py` for the exact script.

## Known limitation of this sample

Google Play reviews skew heavily positive (most of this sample is 4-5
stars), so the project's `sentiment_severity` proxy (`max(0, -sentiment)`)
comes out near zero for most themes here -- there just isn't much negative
sentiment in this particular 150-row sample to detect. This is disclosed
in Progress Report 3 as a real, observed limitation of small samples from
skewed-positive review sources, not a bug in the sentiment scorer itself.
