# AI-Based News Classification System

A lightweight NLP-based fake news detector built in Python using rule-based heuristics.  
Based on the academic assignment from RV Institute of Technology and Management (VTU).

---

## Features

- **Text Preprocessing** — lowercase conversion, punctuation removal, tokenization
- **Fake Keyword Detection** — matches against a curated list of sensational/misinformation terms
- **Sentiment Analysis** — lexicon-based scoring to detect emotional bias
- **Named Entity Recognition** — capitalization heuristic + credible entity bonus
- **Credibility Scoring** — composite score (0–100) combining all features
- **Classification** — "Likely Real" (≥60) or "Possibly Fake" (<60)

---

## Project Structure

```
ai_news_classifier/
├── main.py                  ← Entry point (interactive / demo / single)
├── requirements.txt
├── src/
│   └── classifier.py        ← Core NLP pipeline
├── utils/
│   └── helpers.py           ← Batch processing, CSV/JSON export, stats
├── data/
│   └── sample_news.py       ← Sample real/fake/mixed articles
├── tests/
│   └── test_classifier.py   ← Full unit test suite
└── output/                  ← Generated exports (gitignored)
```

---

## Installation

```bash
pip install -r requirements.txt
```

No external NLP libraries needed — pure Python + stdlib + pytest.

---

## Usage

### Interactive Mode
```bash
python main.py
```
Type any news headline or article, get instant analysis.

### Single Article
```bash
python main.py --text "Scientists at NASA confirmed new lunar water ice discovery."
```

### Batch Demo
```bash
python main.py --demo
```
Runs 13 sample articles, prints statistics, exports `output/results.csv` and `output/results.json`.

### Run Tests
```bash
python -m pytest tests/ -v
```

---

## Algorithm Flow

```
Input Text
    │
    ▼
[Step 1] Preprocess
    │  → lowercase
    │  → remove punctuation
    │  → tokenize
    ▼
[Step 2] Feature Extraction
    │  → fake keyword count
    │  → sentiment score
    │  → named entity count
    ▼
[Step 3] Credibility Scoring
    │  score = 100
    │  score -= fake_count × 10
    │  score -= 15 (if |sentiment| > 2)
    │  score -= 10 (if |sentiment| > 1)
    │  score += named_entity_count × 3
    │  score += credible_entity_hits × 5
    │  score = clamp(0, 100)
    ▼
[Step 4] Classify
    │  ≥ 60 → "Likely Real"
    │  < 60 → "Possibly Fake"
    ▼
AnalysisResult (score, label, confidence, details)
```

---

## Example Output

```
==================================================
      AI NEWS CLASSIFICATION RESULT
==================================================
  Classification  : Likely Real
  Credibility     : 85.0/100
  Confidence      : High
--------------------------------------------------
  Sentiment Score : +1.00
  Fake Keywords   : 0
  Named Entities  : 6
  ✓ Entities Found: NASA, Harvard, WHO, Reuters
==================================================
```

---

## Limitations

- Does not use ML models — accuracy limited by heuristics
- May misclassify satire or sarcasm
- Credible entity list is manually curated

---

## Authors

Srushti Sunil (1RF23CS168) · Samanyu Manohar (1RF23CS144)  
RV Institute of Technology and Management, Bengaluru  
VTU — Analysis and Design of Algorithms (BCS401), 2025
