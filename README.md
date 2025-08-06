# MEMM POS Tagger with Advanced Feature Selection & Beam Search Decoding

## Overview
This project implements a **Maximum Entropy Markov Model (MEMM)** for **Part-of-Speech tagging**,  
enhanced with:
- **Rich feature engineering** (Ratnaparkhi-style lexical & contextual features)
- **Dynamic feature selection** with exact feature count enforcement
- **Viterbi decoding with beam search** for efficient, high-accuracy inference
- **Two model configurations** (large & compact) for performance comparison

Originally developed as part of an NLP assignment, the system has been extended with  
feature optimization and decoding enhancements to achieve competitive accuracy  
while keeping the model compact.

---

## Features
- **Extensive feature families**:
  - Ratnaparkhi-style lexical/contextual features (`f100`–`f107`)
  - Morphological cues: prefixes, suffixes, capitalization, digit patterns
  - Context tags: previous tag, two previous tags
  - Custom domain patterns (`f118+`)
- **Advanced feature selection**:
  - Scores features by frequency, specificity, discriminative power & context relevance
  - Enforces an exact number of features (10,000 for Model 1, 5,000 for Model 2)
  - Balances representation across feature families
- **Two MEMM configurations**:
  - **Model 1**: Larger feature set, beam width = 2
  - **Model 2**: Compact feature set, evaluated via k-fold cross-validation
- **Efficient decoding**:
  - **Viterbi algorithm with beam search**
  - Beam width configurable for speed/accuracy trade-offs
- **Detailed evaluation**:
  - Overall accuracy
  - Per-tag accuracy
  - Summary tables

---

## How It Works
1. **Preprocessing**  
   Extracts lexical, morphological, and contextual features from training data.

2. **Feature Filtering**  
   - Keeps only allowed feature families per model
   - Scores and selects top features to match an exact count

3. **Training**  
   Fits a Maximum Entropy (log-linear) model with L2 regularization.

4. **Inference**  
   - Decodes with **Viterbi + beam search**
   - Keeps only top-K candidate sequences at each step

5. **Evaluation**  
   Reports accuracy (overall & per-tag) with summary tables.

---

## Example Usage

### Run both models:
```bash
python main.py
