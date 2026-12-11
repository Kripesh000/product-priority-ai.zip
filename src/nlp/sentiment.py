"""
<<<<<<< HEAD
Baseline sentiment scoring (lexicon-based).

STATUS (Progress Report 2): still the lexicon baseline from Report 1.
The planned swap to a pretrained Hugging Face transformer
(distilbert-base-uncased-finetuned-sst-2-english or
cardiffnlp/twitter-roberta-base-sentiment-latest) has NOT happened yet --
this dev sandbox has no network access to download model weights.
That swap remains Milestone 2 in Next Steps. The interface below
(score_sentiment) is written so that swap only touches this one file.
=======
Baseline sentiment scoring.

NOTE (progress-report context): this is a lexicon-based baseline built to get
the pipeline running end-to-end while a network connection wasn't available
in the dev environment to download a pretrained transformer model. This
module is intentionally simple and will be swapped for a pretrained model
(e.g. Hugging Face's distilbert-base-uncased-finetuned-sst-2-english) in the
next development pass, per the project proposal. The interface below
(`score_sentiment`) is written so that swap only touches this one file.
>>>>>>> origin/main
"""

from typing import Literal

POSITIVE_WORDS = {
    "love", "great", "easy", "fast", "clean", "quick", "good", "nice",
    "excellent", "helpful", "smooth", "improved", "improvements", "faster",
    "loving",
}

NEGATIVE_WORDS = {
    "crash", "crashes", "crashing", "broken", "fail", "fails", "failed",
    "slow", "frustrating", "confusing", "bug", "spammed", "lose", "lost",
    "problem", "hurts", "irrelevant", "hard", "deleted",
}


def score_sentiment(clean_text: str) -> float:
<<<<<<< HEAD
=======
    """Return a sentiment score in [-1, 1] based on positive/negative word counts."""
>>>>>>> origin/main
    tokens = clean_text.split()
    if not tokens:
        return 0.0
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    if pos + neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def sentiment_label(score: float) -> Literal["positive", "neutral", "negative"]:
    if score > 0.2:
        return "positive"
    if score < -0.2:
        return "negative"
    return "neutral"
<<<<<<< HEAD
=======


if __name__ == "__main__":
    samples = [
        "the app crashes every time i try to upload a photo",
        "i love the new dark mode makes the app so much easier to use",
    ]
    for s in samples:
        sc = score_sentiment(s)
        print(f"{sc:+.2f}  {sentiment_label(sc):8s}  {s}")
>>>>>>> origin/main
