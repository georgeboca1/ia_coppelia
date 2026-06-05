"""NLP text classification pipeline using scikit-learn.

Multiple dictionaries = multiple TF-IDF vectorizer configurations
(different n-gram ranges and vocabulary sizes).
"""
from __future__ import annotations

import time
from typing import Callable

try:
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.naive_bayes import MultinomialNB, ComplementNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (accuracy_score, classification_report,
                                  confusion_matrix)
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ── Dataset categories ─────────────────────────────────────────────────────────

CATEGORY_GROUPS: dict[str, list[str] | None] = {
    "5 categorii (recomandat)": [
        "alt.atheism", "comp.graphics", "rec.sport.hockey",
        "sci.space", "talk.politics.guns",
    ],
    "4 categorii (știință)": [
        "sci.crypt", "sci.electronics", "sci.med", "sci.space",
    ],
    "3 categorii (sport/auto)": [
        "rec.sport.baseball", "rec.sport.hockey", "rec.autos",
    ],
    "Toate (20 categorii)": None,
}

# ── Dictionaries (vectorizer configurations) ───────────────────────────────────

VECTORIZER_CONFIGS: dict[str, dict] = {
    "TF-IDF unigrami (10k)": {
        "ngram_range": (1, 1), "max_features": 10_000,
        "use_idf": True, "sublinear_tf": True,
    },
    "TF-IDF bigrami (20k)": {
        "ngram_range": (1, 2), "max_features": 20_000,
        "use_idf": True, "sublinear_tf": True,
    },
    "TF-IDF trigrami (30k)": {
        "ngram_range": (1, 3), "max_features": 30_000,
        "use_idf": True, "sublinear_tf": True,
    },
    "Bag-of-Words unigrami": {
        "ngram_range": (1, 1), "max_features": 10_000,
        "use_idf": False, "sublinear_tf": False,
    },
    "Bag-of-Words bigrami": {
        "ngram_range": (1, 2), "max_features": 20_000,
        "use_idf": False, "sublinear_tf": False,
    },
}

# ── Classifiers ────────────────────────────────────────────────────────────────

CLASSIFIER_NAMES: list[str] = [
    "Naive Bayes (Multinomial)",
    "Naive Bayes (Complement)",
    "Logistic Regression",
    "SVM (LinearSVC)",
    "Random Forest (100)",
]


def _build_vectorizer(name: str) -> "TfidfVectorizer":
    cfg = VECTORIZER_CONFIGS[name].copy()
    use_idf = cfg.pop("use_idf", True)
    sublinear = cfg.pop("sublinear_tf", True)
    return TfidfVectorizer(use_idf=use_idf, sublinear_tf=sublinear, **cfg)


def _build_classifier(name: str):
    if name == "Naive Bayes (Multinomial)":
        return MultinomialNB()
    if name == "Naive Bayes (Complement)":
        return ComplementNB()
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    if name == "SVM (LinearSVC)":
        return LinearSVC(max_iter=2000, C=1.0)
    if name == "Random Forest (100)":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    raise ValueError(f"Unknown classifier: {name}")


# ── Experiment runner ──────────────────────────────────────────────────────────

def run_experiment(
    clf_name: str,
    vec_name: str,
    categories: list[str] | None = None,
    stop_flag: Callable | None = None,
) -> dict | None:
    """Train and evaluate one (vectorizer, classifier) combination.

    Returns a result dict or None if stopped.
    Raises RuntimeError if scikit-learn is not installed.
    """
    if not SKLEARN_AVAILABLE:
        raise RuntimeError(
            "scikit-learn nu este instalat.\nRulați: pip install scikit-learn"
        )

    train = fetch_20newsgroups(
        subset="train", categories=categories,
        remove=("headers", "footers", "quotes"),
    )
    test = fetch_20newsgroups(
        subset="test", categories=categories,
        remove=("headers", "footers", "quotes"),
    )

    if stop_flag and stop_flag():
        return None

    pipe = Pipeline([
        ("vec", _build_vectorizer(vec_name)),
        ("clf", _build_classifier(clf_name)),
    ])

    t0 = time.perf_counter()
    pipe.fit(train.data, train.target)

    if stop_flag and stop_flag():
        return None

    preds = pipe.predict(test.data)
    elapsed = time.perf_counter() - t0

    acc = accuracy_score(test.target, preds)
    report = classification_report(
        test.target, preds, target_names=train.target_names, digits=3,
    )
    cm = confusion_matrix(test.target, preds)

    return {
        "accuracy": acc,
        "report": report,
        "confusion_matrix": cm,
        "elapsed": elapsed,
        "target_names": list(train.target_names),
        "clf_name": clf_name,
        "vec_name": vec_name,
    }


def run_all_classifiers(
    vec_name: str,
    categories: list[str] | None = None,
    stop_flag: Callable | None = None,
) -> list[dict]:
    """Run every classifier with the given vectorizer. Returns list of results."""
    out: list[dict] = []
    for name in CLASSIFIER_NAMES:
        if stop_flag and stop_flag():
            break
        r = run_experiment(name, vec_name, categories, stop_flag)
        if r:
            out.append(r)
    return out
