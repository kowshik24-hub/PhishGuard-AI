"""URL-focused feature extraction, training, and prediction for PhishGuard."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
import ipaddress
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

LABELS = {"M": "Malicious", "B": "Benign"}
SUSPICIOUS_TERMS = (
    "login", "verify", "account", "update", "secure", "bank", "signin",
    "password", "wallet", "confirm", "support", "billing", "recover",
    "webscr", "ebayisapi", "credential",
)


def _url_parts(value: str):
    text = str(value).strip()
    candidate = text if "://" in text else "//" + text
    try:
        parsed = urlsplit(candidate)
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""
        query = parsed.query or ""
    except ValueError:
        host, path, query = "", text, ""
    return host, path, query


def _url_features(value: str) -> list[float]:
    """Compact structural features; no network request is made."""
    text = str(value).strip().lower()
    host, path, query = _url_parts(text)
    try:
        ipaddress.ip_address(host)
        is_ip = 1.0
    except ValueError:
        is_ip = 0.0

    tokens = re.findall(r"[a-z0-9]+", text)
    digits = sum(ch.isdigit() for ch in text)
    special = sum(ch in "@?&=%_-." for ch in text)
    features = [
        np.log1p(len(text)),
        np.log1p(len(host)),
        np.log1p(len(path)),
        np.log1p(len(query)),
        float(text.startswith("https://")),
        float(text.startswith("http://")),
        float(is_ip),
        float(host.count(".")),
        float(host.count("-")),
        float(text.count("@")),
        float(text.count("//")),
        float(text.count("%")),
        float(text.count("?")),
        float(text.count("=")),
        float(text.count("&")),
        digits / max(len(text), 1),
        special / max(len(text), 1),
        float(len(host.split(".")) if host else 0),
        sum(term in text for term in SUSPICIOUS_TERMS),
        float(bool(re.search(r"https?://", path + query, re.I))),
    ]
    return features


def _feature_matrix(values: list[str], vectorizer: TfidfVectorizer, fit: bool = False):
    text_matrix = vectorizer.fit_transform(values) if fit else vectorizer.transform(values)
    numeric = csr_matrix(np.asarray([_url_features(v) for v in values], dtype=np.float32))
    return hstack([text_matrix, numeric], format="csr")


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
    # Character n-grams are more tolerant of URL punctuation and obfuscation
    # than splitting URLs into ordinary words alone.
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                 min_df=2, max_features=12000, sublinear_tf=True)
    X_train = _feature_matrix(X_train_text, vectorizer, fit=True)
    X_test = _feature_matrix(X_test_text, vectorizer)
    if progress:
        progress("Training URL-feature Logistic Regression...")
    logistic = LogisticRegression(max_iter=1200, class_weight="balanced", random_state=42)
    logistic.fit(X_train, y_train)
    if progress:
        progress("Training URL-feature XGBoost...")
    y_train_bin = np.asarray([1 if y == "M" else 0 for y in y_train])
    xgboost = XGBClassifier(n_estimators=220, max_depth=5, learning_rate=0.06,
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


def predict_url(url: str, models: TrainedModels) -> dict[str, Any]:
    value = url.strip()
    if not value:
        raise ValueError("Enter a URL or page string to analyze.")
    vector = _feature_matrix([value], models.vectorizer)
    lr = str(models.logistic.predict(vector)[0])
    lr_classes = list(models.logistic.classes_)
    lr_probs = models.logistic.predict_proba(vector)[0]
    lr_malicious = float(lr_probs[lr_classes.index("M")]) * 100.0

    xgb_prediction = int(models.xgboost.predict(vector)[0])
    xgb = "M" if xgb_prediction == 1 else "B"
    xgb_malicious = float(models.xgboost.predict_proba(vector)[0][1]) * 100.0

    if lr == xgb:
        consensus = LABELS[lr]
    else:
        consensus = "Review recommended (models disagree)"
    return {
        "logistic": LABELS[lr],
        "xgboost": LABELS[xgb],
        "consensus": consensus,
        "logistic_malicious_score": lr_malicious,
        "xgboost_malicious_score": xgb_malicious,
        "average_malicious_score": (lr_malicious + xgb_malicious) / 2.0,
    }
