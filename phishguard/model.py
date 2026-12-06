"""Training and prediction utilities for PhishGuard."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

LABELS = {"M": "Malicious", "B": "Benign"}


def load_dataset(path: str | Path) -> tuple[list[str], list[str]]:
    frame = pd.read_csv(path)
    required = {"page", "label"}
    if not required.issubset(frame.columns):
        raise ValueError("Dataset must contain 'page' and 'label' columns.")
    frame = frame[["page", "label"]].dropna()
    frame["page"] = frame["page"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip().str.upper()
    frame = frame[frame["page"] != ""]
    unknown = sorted(set(frame["label"]) - set(LABELS))
    if unknown:
        raise ValueError(f"Unsupported labels in dataset: {', '.join(unknown)}. Expected B and M.")
    if frame["label"].nunique() != 2:
        raise ValueError("Dataset must contain both B (Benign) and M (Malicious) labels.")
    return frame["page"].tolist(), frame["label"].tolist()


@dataclass
class TrainedModels:
    vectorizer: TfidfVectorizer
    logistic: LogisticRegression
    xgboost: XGBClassifier
    metrics: dict[str, dict[str, Any]]


def train_models(dataset_path: str | Path, progress=None) -> TrainedModels:
    pages, labels = load_dataset(dataset_path)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        pages, labels, test_size=0.20, random_state=42, stratify=labels
    )
    vectorizer = TfidfVectorizer(tokenizer=_url_tokens, token_pattern=None, lowercase=True,
                                 ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    if progress:
        progress("Training Logistic Regression...")
    logistic = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    logistic.fit(X_train, y_train)
    if progress:
        progress("Training XGBoost...")
    y_train_bin = [1 if y == "M" else 0 for y in y_train]
    xgboost = XGBClassifier(n_estimators=180, max_depth=5, learning_rate=0.08,
                            subsample=0.9, colsample_bytree=0.9, objective="binary:logistic",
                            eval_metric="logloss", n_jobs=4, random_state=42, tree_method="hist")
    xgboost.fit(X_train, y_train_bin)
    metrics = {}
    for name, predictions in (
        ("Logistic Regression", logistic.predict(X_test)),
        ("XGBoost", ["M" if p == 1 else "B" for p in xgboost.predict(X_test)]),
    ):
        metrics[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, pos_label="M", zero_division=0),
            "recall": recall_score(y_test, predictions, pos_label="M", zero_division=0),
            "f1": f1_score(y_test, predictions, pos_label="M", zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=["B", "M"]).tolist(),
        }
    if progress:
        progress("Training complete.")
    return TrainedModels(vectorizer, logistic, xgboost, metrics)


def _url_tokens(value: str) -> list[str]:
    return [token for token in re.split(r"[^a-zA-Z0-9]+", str(value).lower()) if token]


def predict_url(url: str, models: TrainedModels) -> dict[str, str]:
    value = url.strip()
    if not value:
        raise ValueError("Enter a URL or page string to analyze.")
    vector = models.vectorizer.transform([value])
    lr = str(models.logistic.predict(vector)[0])
    xgb = "M" if int(models.xgboost.predict(vector)[0]) == 1 else "B"
    return {"logistic": LABELS[lr], "xgboost": LABELS[xgb],
            "consensus": LABELS["M"] if lr == "M" or xgb == "M" else LABELS["B"]}
