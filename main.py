"""
AI-Based News Classification System
Entry point — run interactively or with a sample batch demo.

Usage:
    python main.py                  → Interactive mode
    python main.py --demo           → Run batch demo on sample data
    python main.py --text "..."     → Analyze a single article
"""

import sys
import os
import argparse

# Ensure src is importable
sys.path.insert(0, os.path.dirname(__file__))

from src.classifier import analyze
from utils.helpers import batch_analyze, export_csv, export_json, print_statistics
from data.sample_news import REAL_NEWS, FAKE_NEWS, MIXED_NEWS


def run_interactive():
    """Interactive mode: user types articles one by one."""
    print("\n" + "=" * 55)
    print("   🔍 AI-Based News Classification System")
    print("   Type 'quit' to exit | Type 'batch' for demo")
    print("=" * 55)

    while True:
        print()
        text = input("📰 Enter news article or headline:\n> ").strip()

        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Stay informed. 👋\n")
            break
        if text.lower() == "batch":
            run_batch_demo()
            continue

        try:
            result = analyze(text)
            print(result.summary())
        except ValueError as e:
            print(f"⚠ Error: {e}")


def run_batch_demo():
    """Run batch analysis on built-in sample data."""
    print("\n" + "=" * 55)
    print("   Running batch demo on sample articles...")
    print("=" * 55)

    all_articles = REAL_NEWS + FAKE_NEWS + MIXED_NEWS
    results = batch_analyze(all_articles)

    print_statistics(results)

    # Export results
    os.makedirs("output", exist_ok=True)
    export_csv(results, "output/results.csv")
    export_json(results, "output/results.json")

    print("\n✅ Demo complete. Outputs saved to output/ folder.")


def run_single(text: str):
    """Analyze a single article from CLI argument."""
    try:
        result = analyze(text)
        print(result.summary())
    except ValueError as e:
        print(f"⚠ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI-Based News Classification System")
    parser.add_argument("--demo", action="store_true", help="Run batch demo on sample data")
    parser.add_argument("--text", type=str, help="Analyze a single article from command line")
    args = parser.parse_args()

    if args.demo:
        run_batch_demo()
    elif args.text:
        run_single(args.text)
    else:
        run_interactive()
