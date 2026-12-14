"""Compare TF-IDF baselines for four-class AG News topic classification.

Expected CSV: headerless AG News train.csv with label,title,description columns.
Run: python classify_news.py path/to/train.csv
"""
from __future__ import annotations
import argparse
import time
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

LABELS = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
SEED = 2026

def load_data(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, encoding="utf-8")
    if raw.shape[1] < 3:
        raise ValueError("Expected AG News CSV columns: label,title,description")
    raw = raw.iloc[:, :3].copy()
    raw.columns = ["label", "title", "description"]
    raw["label"] = pd.to_numeric(raw["label"], errors="coerce")
    raw = raw.dropna(subset=["label"]).copy()
    raw["label"] = raw["label"].astype(int)
    raw["text"] = raw["title"].fillna("").astype(str) + " " + raw["description"].fillna("").astype(str)
    if not set(raw.label.unique()).issubset(LABELS):
        raise ValueError("Labels must use the AG News IDs 1 through 4")
    raw["category"] = raw.label.map(LABELS)
    return raw

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="Path to AG News train.csv")
    args = parser.parse_args()
    data = load_data(args.csv)
    X_train, X_hold, y_train, y_hold = train_test_split(data.text, data.label, test_size=.2, random_state=SEED, stratify=data.label)
    X_valid, X_test, y_valid, y_test = train_test_split(X_hold, y_hold, test_size=.5, random_state=SEED, stratify=y_hold)
    configs = {
        "TF-IDF unigram + LogisticRegression": (TfidfVectorizer(stop_words="english", ngram_range=(1,1), min_df=2, max_features=50000, sublinear_tf=True), LogisticRegression(max_iter=300, C=4.0, random_state=SEED)),
        "TF-IDF 1-2 grams + LinearSVC": (TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=2, max_features=70000, sublinear_tf=True), LinearSVC(C=1.0)),
        "TF-IDF unigram + MultinomialNB": (TfidfVectorizer(stop_words="english", ngram_range=(1,1), min_df=2, max_features=50000, sublinear_tf=True), MultinomialNB(alpha=.5)),
    }
    fitted = {}
    rows = []
    for name, (vectorizer, model) in configs.items():
        start = time.perf_counter()
        train_matrix = vectorizer.fit_transform(X_train)
        valid_matrix = vectorizer.transform(X_valid)
        model.fit(train_matrix, y_train)
        prediction = model.predict(valid_matrix)
        fitted[name] = (vectorizer, model)
        rows.append({"model": name, "validation_accuracy": accuracy_score(y_valid, prediction), "validation_macro_f1": f1_score(y_valid, prediction, average="macro"), "seconds": time.perf_counter()-start})
    comparison = pd.DataFrame(rows).sort_values("validation_macro_f1", ascending=False)
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    best = comparison.iloc[0]["model"]
    vectorizer, model = fitted[best]
    # Refit the selected configuration on train + validation only; hold out test until this point.
    X_dev = pd.concat([X_train, X_valid]); y_dev = pd.concat([y_train, y_valid])
    final_matrix = vectorizer.fit_transform(X_dev)
    model.fit(final_matrix, y_dev)
    test_prediction = model.predict(vectorizer.transform(X_test))
    print(f"\nSelected: {best}")
    print(f"Test accuracy: {accuracy_score(y_test, test_prediction):.4f}")
    print(f"Test macro-F1: {f1_score(y_test, test_prediction, average='macro'):.4f}")
    print(classification_report(y_test, test_prediction, labels=list(LABELS), target_names=list(LABELS.values()), digits=3, zero_division=0))

if __name__ == "__main__":
    main()

