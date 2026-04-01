"""
Unit tests for AI-Based News Classification System.
Run with: python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import unittest
from src.classifier import (
    preprocess,
    extract_fake_keywords,
    compute_sentiment,
    detect_named_entities,
    compute_credibility,
    classify,
    analyze,
    AnalysisResult,
)


# ─────────────── Preprocessing Tests ───────────────

class TestPreprocess(unittest.TestCase):
    def test_lowercase(self):
        _, tokens = preprocess("Breaking NEWS about NASA")
        self.assertIn("breaking", tokens)
        self.assertIn("nasa", tokens)

    def test_punctuation_removed(self):
        clean, _ = preprocess("Hello, world! This is a test.")
        self.assertNotIn(",", clean)
        self.assertNotIn("!", clean)

    def test_tokenization(self):
        _, tokens = preprocess("one two three")
        self.assertEqual(tokens, ["one", "two", "three"])

    def test_empty_tokens_skipped(self):
        _, tokens = preprocess("a  b   c")
        for t in tokens:
            self.assertGreater(len(t), 1)


class TestFakeKeywords(unittest.TestCase):
    def test_detects_fake_words(self):
        count, found = extract_fake_keywords(["this", "is", "shocking", "and", "a", "hoax"])
        self.assertEqual(count, 2)
        self.assertIn("shocking", found)
        self.assertIn("hoax", found)

    def test_no_fake_words(self):
        count, found = extract_fake_keywords(["scientists", "confirmed", "results"])
        self.assertEqual(count, 0)
        self.assertEqual(found, [])


class TestSentiment(unittest.TestCase):
    def test_positive_sentiment(self):
        score = compute_sentiment(["great", "excellent", "good"])
        self.assertGreater(score, 0)

    def test_negative_sentiment(self):
        score = compute_sentiment(["terrible", "horrible", "awful"])
        self.assertLess(score, 0)

    def test_neutral_sentiment(self):
        score = compute_sentiment(["the", "article", "mentions", "data"])
        self.assertEqual(score, 0.0)


class TestNamedEntityRecognition(unittest.TestCase):
    def test_detects_capitalized_words(self):
        count, entities = detect_named_entities("Scientists at NASA and Harvard conducted the study.")
        self.assertGreaterEqual(count, 2)

    def test_no_entities_in_lowercase(self):
        count, _ = detect_named_entities("this is a simple lowercase sentence")
        self.assertEqual(count, 0)


class TestCredibility(unittest.TestCase):
    def test_max_score_no_fake(self):
        score = compute_credibility(0, 0.0, 0, [])
        self.assertEqual(score, 100.0)

    def test_penalizes_fake_keywords(self):
        score_no_fake = compute_credibility(0, 0.0, 0, [])
        score_with_fake = compute_credibility(3, 0.0, 0, [])
        self.assertLess(score_with_fake, score_no_fake)

    def test_penalizes_high_sentiment(self):
        score_neutral = compute_credibility(0, 0.0, 0, [])
        score_extreme = compute_credibility(0, 3.0, 0, [])
        self.assertLess(score_extreme, score_neutral)

    def test_rewards_named_entities(self):
        # Start with 1 fake keyword so base < 100, then entities should boost vs no-NER
        score_no_ner = compute_credibility(1, 0.0, 0, [])
        score_with_ner = compute_credibility(1, 0.0, 5, ["NASA", "Harvard"])
        self.assertGreater(score_with_ner, score_no_ner)

    def test_score_clamped_0_to_100(self):
        score = compute_credibility(100, 50.0, 0, [])
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)


class TestClassification(unittest.TestCase):
    def test_likely_real_above_60(self):
        self.assertEqual(classify(75.0), "Likely Real")
        self.assertEqual(classify(60.0), "Likely Real")

    def test_possibly_fake_below_60(self):
        self.assertEqual(classify(59.9), "Possibly Fake")
        self.assertEqual(classify(0.0), "Possibly Fake")


class TestAnalyzePipeline(unittest.TestCase):
    def test_real_news_article(self):
        text = (
            "NASA confirmed that scientists at Harvard University "
            "have successfully developed a new vaccine. The WHO endorsed "
            "the findings published in a peer-reviewed journal."
        )
        result = analyze(text)
        self.assertIsInstance(result, AnalysisResult)
        self.assertEqual(result.classification, "Likely Real")
        self.assertGreaterEqual(result.credibility_score, 60)

    def test_fake_news_article(self):
        text = (
            "SHOCKING miracle cure exposed! Secret scam banned by government. "
            "Unbelievable hoax proof of fraud conspiracy revealed!"
        )
        result = analyze(text)
        self.assertEqual(result.classification, "Possibly Fake")
        self.assertLess(result.credibility_score, 60)

    def test_raises_on_empty_input(self):
        with self.assertRaises(ValueError):
            analyze("")

    def test_result_has_all_fields(self):
        result = analyze("The UN reported positive developments in climate policy.")
        self.assertTrue(hasattr(result, "credibility_score"))
        self.assertTrue(hasattr(result, "classification"))
        self.assertTrue(hasattr(result, "confidence"))
        self.assertTrue(hasattr(result, "sentiment_score"))
        self.assertTrue(hasattr(result, "fake_keyword_count"))

    def test_confidence_levels(self):
        result = analyze("great excellent wonderful good reliable confirmed accurate")
        self.assertIn(result.confidence, ["High", "Moderate", "Low", "Very Low"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
