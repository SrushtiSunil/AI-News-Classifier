"""
Utility functions: batch processing, CSV export, report generation.
"""

import csv
import json
from pathlib import Path
from typing import List
from src.classifier import analyze, AnalysisResult


def batch_analyze(texts: List[str]) -> List[AnalysisResult]:
    """Analyze a list of news texts and return results."""
    results = []
    for i, text in enumerate(texts, 1):
        try:
            result = analyze(text)
            results.append(result)
            print(f"[{i}/{len(texts)}] {result.classification} | Score: {result.credibility_score:.1f} | {text[:60]}...")
        except ValueError as e:
            print(f"[{i}/{len(texts)}] Skipped — {e}")
    return results


def export_csv(results: List[AnalysisResult], filepath: str = "output/results.csv"):
    """Export analysis results to a CSV file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "text_preview", "classification", "credibility_score", "confidence",
            "sentiment_score", "fake_keyword_count", "named_entity_count",
            "fake_keywords_found",
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "text_preview": r.raw_text[:80],
                "classification": r.classification,
                "credibility_score": round(r.credibility_score, 1),
                "confidence": r.confidence,
                "sentiment_score": round(r.sentiment_score, 2),
                "fake_keyword_count": r.fake_keyword_count,
                "named_entity_count": r.named_entity_count,
                "fake_keywords_found": ", ".join(r.fake_keywords_found),
            })
    print(f"✅ CSV saved → {filepath}")


def export_json(results: List[AnalysisResult], filepath: str = "output/results.json"):
    """Export results to JSON."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    data = [
        {
            "text": r.raw_text,
            "classification": r.classification,
            "credibility_score": round(r.credibility_score, 1),
            "confidence": r.confidence,
            "sentiment_score": round(r.sentiment_score, 2),
            "fake_keywords": r.fake_keywords_found,
            "named_entities": r.named_entities_found[:10],
        }
        for r in results
    ]
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"✅ JSON saved → {filepath}")


def print_statistics(results: List[AnalysisResult]):
    """Print summary statistics for a batch of results."""
    total = len(results)
    if total == 0:
        print("No results to summarize.")
        return

    real_count = sum(1 for r in results if r.classification == "Likely Real")
    fake_count = total - real_count
    avg_score = sum(r.credibility_score for r in results) / total
    avg_sentiment = sum(r.sentiment_score for r in results) / total

    print("\n" + "=" * 50)
    print("         BATCH STATISTICS SUMMARY")
    print("=" * 50)
    print(f"  Total Articles Analyzed : {total}")
    print(f"  Likely Real             : {real_count} ({real_count/total*100:.1f}%)")
    print(f"  Possibly Fake           : {fake_count} ({fake_count/total*100:.1f}%)")
    print(f"  Avg Credibility Score   : {avg_score:.1f}/100")
    print(f"  Avg Sentiment Score     : {avg_sentiment:+.2f}")
    print("=" * 50)
