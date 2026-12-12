"""
Weeks 8-9: runs the exact same pipeline as run_demo.py, but against a real
external dataset instead of the 20-row placeholder -- the first time this
project's clean -> cluster -> sentiment -> score -> persist pipeline has
been exercised on data this project's author did not write by hand.

Dataset: 150 real Google Play reviews of Telegram (org.telegram.messenger),
sampled (seed=42) from the sealuzh/user_quality GitHub repository (Grano,
Di Sorbo, Mercaldo, Visaggio & Panichella, "Software Applications User
Reviews", WAMA 2017 -- the same corpus behind Hugging Face's `app_reviews`
dataset). Pulled via `git clone https://github.com/sealuzh/user_quality`,
since this dev sandbox can reach github.com even though it cannot reach
pypi.org, kaggle.com, or huggingface.co directly. See data/real/README.md
for exactly how the sample was drawn.

Writes to its own database (data/real_run.db) so this does not mix with
or overwrite the placeholder demo's data/product_priority.db.
"""

import sys
import pandas as pd

sys.path.insert(0, "src")
from preprocessing.kaggle_adapter import map_dataframe
import run_demo

RAW_SAMPLE = "data/real/telegram_app_reviews_sample.csv"
NORMALIZED_OUT = "data/real/telegram_normalized.csv"
REAL_DB_PATH = "data/real_run.db"


def main():
    raw = pd.read_csv(RAW_SAMPLE)
    mapped = map_dataframe(raw, source="sealuzh_app_reviews")
    mapped.to_csv(NORMALIZED_OUT, index=False)
    print(f"[kaggle_adapter] normalized {len(mapped)} real rows "
          f"(source=sealuzh_app_reviews) -> {NORMALIZED_OUT}\n")

    run_demo.main(
        csv_path=NORMALIZED_OUT,
        db_path=REAL_DB_PATH,
        n_clusters=5,
        run_notes="run_real_data_demo.py: 150 real Telegram app reviews (sealuzh/user_quality)",
    )


if __name__ == "__main__":
    main()
