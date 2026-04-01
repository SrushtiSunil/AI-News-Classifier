"""
AI-Based News Classification System
Core classifier module with preprocessing, feature extraction, scoring, and classification.
"""

import re
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any

from src.ml_model import MLClassifier

ml = MLClassifier()

# ─────────────────────────── Data Stores ───────────────────────────

FAKE_KEYWORDS: set = {
    "shocking", "miracle", "secret", "banned", "cure", "hoax",
    "exposed", "urgent", "unbelievable", "conspiracy", "proof",
    "fake", "scam", "lie", "fraud", "clickbait", "rumor", "debunked",
    "suspicious", "anonymous", "alleged", "sensational", "propaganda",
    "fabricated", "misleading", "manipulated", "exclusive", "breaking",
}

SENTIMENT_LEXICON: dict = {
    # Positive
    "good": 1.0, "great": 1.2, "excellent": 1.5, "amazing": 1.3,
    "wonderful": 1.2, "positive": 1.0, "success": 1.0, "effective": 1.0,
    "proven": 1.0, "reliable": 1.0, "accurate": 1.0, "confirmed": 1.0,
    # Negative
    "bad": -1.0, "terrible": -1.5, "awful": -1.5, "horrible": -1.4,
    "fake": -1.0, "wrong": -0.8, "false": -1.2, "dangerous": -1.3,
    "harmful": -1.2, "corrupt": -1.3, "evil": -1.5, "crisis": -1.0,
    "disaster": -1.2, "failure": -1.0, "attack": -1.0, "kill": -1.5,
}

CREDIBLE_ENTITIES: set = {
    "nasa", "who", "cdc", "fda", "un", "unicef", "harvard", "mit",
    "stanford", "oxford", "cambridge", "bbc", "reuters", "ap",
    "washington", "delhi", "london", "paris", "tokyo", "beijing",
}

# ─────────────────────────── Result Model ───────────────────────────

@dataclass
class AnalysisResult:
    raw_text: str
    tokens: List[str]
    fake_keywords_found: List[str]
    fake_keyword_count: int
    sentiment_score: float
    named_entity_count: int
    named_entities_found: List[str]
    credibility_score: float
    classification: str
    confidence: str = field(init=False)

    def __post_init__(self):
        if self.credibility_score >= 80:
            self.confidence = "High"
        elif self.credibility_score >= 60:
            self.confidence = "Moderate"
        elif self.credibility_score >= 40:
            self.confidence = "Low"
        else:
            self.confidence = "Very Low"

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "      AI NEWS CLASSIFICATION RESULT",
            "=" * 50,
            f"  Classification  : {self.classification}",
            f"  Credibility     : {self.credibility_score:.1f}/100",
            f"  Confidence      : {self.confidence}",
            "-" * 50,
            f"  Sentiment Score : {self.sentiment_score:+.2f}",
            f"  Fake Keywords   : {self.fake_keyword_count}",
            f"  Named Entities  : {self.named_entity_count}",
        ]
        if self.fake_keywords_found:
            lines.append(f"  ⚠ Flagged Words : {', '.join(self.fake_keywords_found)}")
        if self.named_entities_found:
            lines.append(f"  ✓ Entities Found: {', '.join(self.named_entities_found[:5])}")
        lines.append("=" * 50)
        return "\n".join(lines)

# ─────────────────────────── Pipeline Steps ───────────────────────────

def preprocess(text: str) -> Tuple[str, List[str]]:
    """Lowercase, remove punctuation, tokenize."""
    lower = text.lower()
    clean = re.sub(r"[^\w\s]", " ", lower)
    tokens = [t for t in clean.split() if len(t) > 1]
    return clean, tokens


def extract_fake_keywords(tokens: List[str]) -> Tuple[int, List[str]]:
    found = [t for t in tokens if t in FAKE_KEYWORDS]
    return len(found), found


def compute_sentiment(tokens: List[str]) -> float:
    return sum(SENTIMENT_LEXICON.get(t, 0.0) for t in tokens)


def detect_named_entities(text: str) -> Tuple[int, List[str]]:
    words = text.split()
    entities = []

    for i, word in enumerate(words):
        clean_word = re.sub(r"[^\w]", "", word)
        if not clean_word:
            continue
        if i > 0 and clean_word[0].isupper():
            entities.append(clean_word)

    return len(entities), entities


def compute_credibility(
    fake_count: int,
    sentiment_score: float,
    named_entity_count: int,
    named_entities: List[str],
) -> float:
    score = 100.0

    # Penalize fake indicators
    score -= fake_count * 10

    # Penalize extreme sentiment
    if abs(sentiment_score) > 2.0:
        score -= 20
    elif abs(sentiment_score) > 1.0:
        score -= 10

    # Penalize lack of entities (important fix)
    if named_entity_count == 0:
        score -= 15

    # Reward entities
    score += named_entity_count * 3

    # Bonus credible sources
    lower_entities = {e.lower() for e in named_entities}
    credible_hits = lower_entities & CREDIBLE_ENTITIES
    score += len(credible_hits) * 5

    return max(0.0, min(100.0, score))


def classify(score: float) -> str:
    return "Likely Real" if score >= 60 else "Possibly Fake"

# ─────────────────────────── Main Entry ───────────────────────────

def analyze(text: str) -> AnalysisResult:
    """Run full pipeline."""

    if not text or not text.strip():
        raise ValueError("Input text cannot be empty.")

    clean_text, tokens = preprocess(text)

    fake_count, fake_found = extract_fake_keywords(tokens)
    sentiment = compute_sentiment(tokens)
    ner_count, entities = detect_named_entities(text)

    base_score = compute_credibility(
        fake_count, sentiment, ner_count, entities
    )

    # ML Prediction (safe handling)
    ml_result: Dict[str, Any] = ml.predict(clean_text)

    if isinstance(ml_result, dict) and "confidence" in ml_result:
        ml_score = float(ml_result.get("confidence", 0)) * 100
        final_score = (base_score * 0.4) + (ml_score * 0.6)
    else:
        final_score = base_score

    label = classify(final_score)

    return AnalysisResult(
        raw_text=text,
        tokens=tokens,
        fake_keywords_found=fake_found,
        fake_keyword_count=fake_count,
        sentiment_score=sentiment,
        named_entity_count=ner_count,
        named_entities_found=entities,
        credibility_score=final_score,
        classification=label,
    )