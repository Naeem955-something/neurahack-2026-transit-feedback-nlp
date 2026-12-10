<div align="center">

# NeuraHack 2026 — Mock Preliminary Round

### Multilingual Public Transport Feedback & Complaint Classification

![Competition](https://img.shields.io/badge/Competition-NeuraHack%202026%20%7C%20Mock%20Prelim-0A66C2?style=for-the-badge)
![Team](https://img.shields.io/badge/Team-Nothing-1F2937?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Hybrid%20NLP%20Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
[![CV Accuracy](https://img.shields.io/badge/5--Fold%20Stratified%20CV-%3E96%25%20Accuracy-16A34A?style=for-the-badge)](#validation--results)

An end-to-end, reproducible natural language processing (NLP) pipeline designed to classify noisy, code-mixed Dhaka public transit passenger feedback (**Bangla**, **Romanized Banglish**, and **English**) into six operational service categories (`0–5`).

[Overview](#problem-overview) · [Taxonomy](#category-taxonomy) · [Architecture](#pipeline-architecture) · [Methodology](#methodology--feature-engineering) · [Results](#validation--results) · [Quick Start](#reproducibility--quick-start)

</div>

---

## Table of Contents

- [Problem Overview](#problem-overview)
- [Category Taxonomy](#category-taxonomy)
- [Pipeline Architecture](#pipeline-architecture)
- [Methodology & Feature Engineering](#methodology--feature-engineering)
  - [1. Multi-Pass Wrapper Normalization](#1-multi-pass-wrapper-normalization)
  - [2. Hybrid Tri-Branch Feature Representation](#2-hybrid-tri-branch-feature-representation)
  - [3. Classification & Cross-Validation](#3-classification--cross-validation)
- [Validation & Results](#validation--results)
- [Repository Structure](#repository-structure)
- [Reproducibility & Quick Start](#reproducibility--quick-start)
- [Team](#team)

---

## Problem Overview

Passenger feedback on public transportation in Dhaka rarely arrives in clean, monolingual prose. Commuters routinely mix **Bengali script (বাংলা)**, **Romanized Banglish** (e.g., *deri*, *bhara*, *tepoka*, *chhinatai*), and **English** within a single short message—often wrapped in conversational greetings, urgency markers, or polite closing phrases, alongside informal spelling variants.

This project implements a lightweight, interpretable, and high-accuracy multi-class text classification system capable of routing commuter reports across six actionable transit operations categories without requiring heavy transformer inference overhead.

---

## Category Taxonomy

Every passenger complaint or inquiry is mapped to one of six operational classes (`0–5`):

| Label | Category | Operational Scope & Examples | Representative Multilingual Cues |
| :---: | :--- | :--- | :--- |
| **`0`** | **Delay & Schedule** | Traffic congestion, late arrivals, prolonged waiting, missed schedules, vehicle breakdowns | `late`, `deri`, `দেরি`, `যানজট`, `breakdown`, `নষ্ট`, `সময়সূচী`, `atke` |
| **`1`** | **Fare & Billing** | Overcharging, refusal of half/student fare, Rapid Pass & bKash deduction discrepancies | `fare`, `ভাড়া`, `taka`, `টাকা`, `bkash`, `বিকাশ`, `student fare`, `half fare`, `rapid pass` |
| **`2`** | **Safety & Security** | Reckless driving, racing, open doors, pickpocketing, snatching, passenger harassment | `unsafe`, `নিরাপদ`, `reckless`, `বেপরোয়া`, `পকেটমার`, `ছিনতাই`, `harass`, `accident` |
| **`3`** | **Hygiene & Cleanliness** | Unsanitary interiors, pests (cockroaches/lizards), foul odors, spitting, litter, water leaks | `dirty`, `নোংরা`, `cockroach`, `তেলাপোকা`, `গন্ধ`, `spit`, `থুতু`, `garbage`, `আবর্জনা` |
| **`4`** | **Staff Behavior & Operations** | Conductor/helper rudeness, skipped stops, overcrowding, reserved seat violations, AC failure | `conductor`, `কন্ডাক্টর`, `misbehav`, `skip`, `থামায়নি`, `women seat`, `ভিড়`, `গরম` |
| **`5`** | **Inquiries & Feedback** | Lost & found items, new route/timetable queries, accessibility, app/website suggestions, praise | `lost`, `হারানো`, `bag`, `timetable`, `app`, `অ্যাপ`, `wheelchair`, `tracking`, `ধন্যবাদ` |

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Input Datasets<br/>(sample.csv & test.csv)"] --> B["3-Pass Regex Cleaning<br/>clean_text()"]
    B --> C["Word TF-IDF<br/>1–2 n-grams"]
    B --> D["Char-WB TF-IDF<br/>3–5 subword n-grams"]
    B --> E["DomainFeatureExtractor<br/>6-class semantic counts × 3.0"]
    C --> F["FeatureUnion"]
    D --> F
    E --> F
    F --> G["Logistic Regression<br/>(C=5.0, max_iter=1000)"]
    G --> H["5-Fold Stratified CV<br/>(>96% Accuracy)"]
    G --> I["submission.csv<br/>(300 Test Predictions)"]
```

---

## Methodology & Feature Engineering

### 1. Multi-Pass Wrapper Normalization

Real-world commuter complaints frequently begin with conversational openers (e.g., `hi`, `bhai`, `দেখুন`, `sotti bolte`) and end with generic pleas or sign-offs (e.g., `please look into it`, `এর সমাধান চাই`, `dhonnobad`, `bhison kharap`, hashtags, repeated `!`). Left untouched, these wrappers introduce spurious correlation across unrelated classes.

The `clean_text()` preprocessor runs **three iterative regex normalization passes** (`re.I`) to strip nested leading and trailing discourse wrappers while preserving the core semantic body of each complaint.

### 2. Hybrid Tri-Branch Feature Representation

A `scikit-learn` `FeatureUnion` combines three complementary views of each normalized message:

| Branch | Configuration | Role in Multilingual Classification |
| :--- | :--- | :--- |
| **`word_tfidf`** | `TfidfVectorizer(ngram_range=(1, 2), min_df=1)` | Captures exact lexical tokens and short collocations across English, Banglish, and Bangla. |
| **`char_tfidf`** | `TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=1)` | Provides resilience to Romanized spelling variations (e.g., *deri* / *দেরি* / *দোরি*, *pokcet* / *pocket*), morphological suffixes, and partial transliterations. |
| **`domain`** | `DomainFeatureExtractor()` *(custom `BaseEstimator`, `TransformerMixin`)* | Computes 6 class-specific semantic intent scores using **209 curated multilingual regex patterns** (31–38 patterns per class), scaled by a factor of `3.0` to anchor sparse or short queries. |

### 3. Classification & Cross-Validation

- **Estimator**: Multi-class `LogisticRegression(C=5.0, max_iter=1000, random_state=42)` operating on the concatenated sparse + dense `FeatureUnion` space.
- **Validation Strategy**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` optimizing classification accuracy while preserving class proportions across folds.
- **Full-Data Retraining**: After cross-validation, the pipeline is refit on the complete labeled `sample.csv` dataset before generating predictions on `test.csv`.

---

## Validation & Results

- **Cross-Validation Performance**: **>96% 5-Fold Stratified CV Accuracy** on the labeled training set.
- **Test Set Predictions (`submission.csv`)**: `300` test records covering IDs `1001` through `1300`.

<details>
<summary><strong>View Test Prediction Distribution (300 Samples)</strong></summary>

| Label | Category | Predicted Count | Share (%) |
| :---: | :--- | :---: | :---: |
| `0` | Delay & Schedule | 51 | 17.0% |
| `1` | Fare & Billing | 86 | 28.7% |
| `2` | Safety & Security | 43 | 14.3% |
| `3` | Hygiene & Cleanliness | 39 | 13.0% |
| `4` | Staff Behavior & Operations | 50 | 16.7% |
| `5` | Inquiries & Feedback | 31 | 10.3% |
| **Total** | **All Categories** | **300** | **100.0%** |

</details>

---

## Repository Structure

```text
NeuraHack_Mock_Preli_Nothing/
├── README.md          # Project documentation and technical overview
├── Run.ipynb          # End-to-end training, validation, and Kaggle packaging notebook
└── submission.csv     # Generated predictions for test IDs 1001–1300 (id, label)
```

> **Note:** When executed inside Kaggle, `Run.ipynb` also exports `/kaggle/working/notebook.ipynb`, `/kaggle/working/.env`, `/kaggle/working/README.md`, and `/kaggle/working/submission.csv`, then bundles all four deliverables into `/kaggle/working/NeuraHack_Mock_Preli_Nothing.zip`.

---

## Reproducibility & Quick Start

### Prerequisites

- Python `3.13` (`3.13.18` kernel metadata)
- Core dependencies: `numpy`, `pandas`, `scikit-learn`, `jupyter`

```bash
pip install numpy pandas scikit-learn jupyter
```

### Running the Pipeline

1. **On Kaggle (Default Setup)**
   - Attach the competition dataset containing `sample.csv` and `test.csv` (either unpacked or inside a `.zip` archive under `/kaggle/input/`).
   - Run all cells in `Run.ipynb`. The notebook automatically discovers the input files, prints the 5-fold Stratified CV accuracy, writes `submission.csv`, and creates `NeuraHack_Mock_Preli_Nothing.zip` in `/kaggle/working/`.

2. **Local Execution**
   - Update the input discovery loop and `/kaggle/working/` output paths in `Run.ipynb` to point to your local data directory containing `sample.csv` and `test.csv`, then execute the notebook:
   ```bash
   jupyter nbconvert --to notebook --execute Run.ipynb --inplace
   ```

---

## Team

**Team Nothing** — *NeuraHack 2026 Mock Preliminary Round*
