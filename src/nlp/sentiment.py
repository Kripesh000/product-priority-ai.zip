"""
Baseline sentiment scoring (lexicon-based).

STATUS (Progress Report 2): still the lexicon baseline from Report 1.
The planned swap to a pretrained Hugging Face transformer
(distilbert-base-uncased-finetuned-sst-2-english or
cardiffnlp/twitter-roberta-base-sentiment-latest) has NOT happened yet --
this dev sandbox has no network access to download model weights.
That swap remains Milestone 2 in Next Steps. The interface below
(score_sentiment) is written so that swap only touches this one file.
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
