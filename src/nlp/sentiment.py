"""
Sentiment scoring: a lexicon-based baseline, and an optional pretrained
transformer scorer that falls back to the lexicon baseline when the
`transformers`/`torch` packages (or their model weights) aren't available.

STATUS (Week 7): TransformerSentimentScorer is implemented against the
Hugging Face `pipeline` API, but it has NOT been run successfully in this
dev sandbox -- there's no network access here to install `transformers`/
`torch` or download model weights. What IS verified here: the fallback
path (score_sentiment / TransformerSentimentScorer when the package is
missing) runs and returns correctly-shaped output. The transformer path
itself still needs to be run on a machine with those packages installed
before it can be called "working," not just "written."
"""

from typing import Literal, Optional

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
    """Lexicon-based baseline. Always available, no dependencies."""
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


class TransformerSentimentScorer:
    """
    Wraps a Hugging Face sentiment-analysis pipeline, with a deterministic
    fallback to the lexicon baseline when the required packages or model
    weights are unavailable (e.g. no network access, package not installed).

    Output is always normalized to [-1, 1] regardless of which path ran,
    so callers (theming/scoring code) never need to know which one fired.
    """

    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"):
        self.model_name = model_name
        self._pipeline = None
        self._using_fallback = False
        self._load_error: Optional[str] = None
        self._try_load()

    def _try_load(self) -> None:
        try:
            from transformers import pipeline  # noqa: F401 (optional dependency)
            self._pipeline = pipeline(
                "sentiment-analysis", model=self.model_name, truncation=True
            )
            self._using_fallback = False
        except Exception as exc:  # ImportError, OSError on missing weights, etc.
            self._pipeline = None
            self._using_fallback = True
            self._load_error = f"{type(exc).__name__}: {exc}"

    @property
    def using_fallback(self) -> bool:
        return self._using_fallback

    def score_batch(self, texts: list) -> list:
        """Score a batch of already-cleaned texts. Returns scores in [-1, 1]."""
        if not texts:
            return []
        if self._using_fallback:
            return [score_sentiment(t) for t in texts]

        results = self._pipeline(texts, batch_size=16)
        scores = []
        for r in results:
            signed = r["score"] if r["label"] == "POSITIVE" else -r["score"]
            scores.append(round(signed, 4))
        return scores

    def score(self, clean_text: str) -> float:
        return self.score_batch([clean_text])[0]
