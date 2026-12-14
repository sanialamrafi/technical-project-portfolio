# AG News Text Classification

**Project type:** Applied text-classification experiment  
**Year:** 2026

## Goal

Classify English news articles into World, Sports, Business, and Sci/Tech categories, then compare sparse text features and classical machine-learning models using a held-out evaluation.

## Approach

- Loaded the 120,000-example labeled AG News training split.
- Created a stratified 80/10/10 train, validation, and test split.
- Established a unigram TF-IDF + Logistic Regression baseline.
- Compared word n-gram TF-IDF + LinearSVC and unigram TF-IDF + Multinomial Naive Bayes.
- Selected the final model using validation macro-F1, then evaluated once on the held-out test split.
- Reviewed topic-overlap errors, including sports/business stories with technology-related language.

## Results

| Model | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 92.03% | 0.9202 |
| Word n-gram TF-IDF + LinearSVC | 92.67% | 0.9266 |
| Unigram TF-IDF + Multinomial Naive Bayes | 91.28% | 0.9126 |

The selected LinearSVC model achieved **92.37% test accuracy** and **0.9236 test macro-F1**.

## Tools

Python · pandas · scikit-learn · TF-IDF · Logistic Regression · LinearSVC · Multinomial Naive Bayes · macro-F1 · stratified evaluation

## Scope and data

This is a documented model-comparison experiment on the AG News benchmark. It is not a deployed news service. The notebook and raw dataset are not included here; the public page summarizes the methodology and recorded metrics without personal identifiers. Consult the dataset's original terms before reuse.

