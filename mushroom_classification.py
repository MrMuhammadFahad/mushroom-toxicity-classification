"""
Mushroom toxicity classification: SVM, k-NN, MLP, and RBF-network-style classifier.

Dataset: UCI / OpenML Mushroom (Kaggle host name: "Mushroom Classification" by UCIml).
https://www.kaggle.com/datasets/uciml/mushroom-classification
OpenML: https://www.openml.org/d/24
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.datasets import fetch_openml

RANDOM_STATE = 42
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_mushroom_data() -> tuple[pd.DataFrame, np.ndarray, list[str], str]:
    """Fetch OpenML mushrooms (id=24), return X (categorical), y encoded 0/1, feature names, target name."""
    bunch = fetch_openml(data_id=24, as_frame=True, parser="auto")
    X = bunch.data
    y_raw = bunch.target
    # Target is often 'e' / 'p' (edible / poisonous) or 'EDIBLE' / 'POISONOUS'
    y_str = y_raw.astype(str).str.lower().str.strip()
    y = ((y_str.str[0] == "p") | (y_str.str.contains("poison", case=False, na=False))).astype(
        int
    )
    feature_names: list[str] = list(X.columns)
    return X, y, feature_names, str(bunch.target.name)


def build_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    """All mushroom attributes are nominal in this classic dataset."""
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    return ColumnTransformer(
        [("cat", ohe, feature_names)],
        remainder="drop",
    )


def get_models() -> dict[str, Pipeline | object]:
    """
    Four distinct models (per project brief):
    - SVM: linear SVM on one-hot features (separate from RBF network).
    - k-NN: distance on encoded features; scale helps many implementations.
    - MLP: feedforward network on dense one-hot input.
    - RBF "network": Nystroem RBF feature map + linear SGD (RBF layer + readout).
    """
    return {
        "SVM (Linear)": LinearSVC(
            C=1.0,
            dual="auto",
            class_weight="balanced",
            max_iter=5000,
            random_state=RANDOM_STATE,
        ),
        "k-NN (k=5)": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            p=2,
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=RANDOM_STATE,
        ),
        "RBF network (Nystroem+SGD)": Pipeline(
            [
                (
                    "rbf",
                    Nystroem(
                        kernel="rbf",
                        gamma=0.05,
                        n_components=800,
                        random_state=RANDOM_STATE,
                    ),
                ),
                (
                    "clf",
                    SGDClassifier(
                        loss="log_loss",
                        max_iter=3000,
                        early_stopping=False,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def need_scaled_model(name: str) -> bool:
    return name.startswith("k-NN") or name == "MLP" or "RBF network" in name


def need_dense_only(name: str) -> bool:
    """LinearSVC can take sparse; MLP and RBFSampler expect dense in this pipeline."""
    return name in ("MLP", "RBF network (Nystroem+SGD)")


def evaluate_models(
    X: pd.DataFrame,
    y: np.ndarray,
    feature_names: list[str],
) -> tuple[dict[str, dict[str, float]], str]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(feature_names)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    models = get_models()
    metrics: dict[str, dict[str, float]] = {}
    text_reports: list[str] = []

    for name, est in models.items():
        if need_dense_only(name) or need_scaled_model(name):
            Xtr = X_train_t.toarray() if hasattr(X_train_t, "toarray") else np.asarray(X_train_t, dtype=np.float32)
            Xte = X_test_t.toarray() if hasattr(X_test_t, "toarray") else np.asarray(X_test_t, dtype=np.float32)
        else:
            Xtr, Xte = X_train_t, X_test_t

        if need_scaled_model(name) and "RBF network" not in name:
            sc = StandardScaler(with_mean=True)
            Xtr = sc.fit_transform(Xtr)
            Xte = sc.transform(Xte)
        if "RBF network" in name:
            # RBFSampler is first in pipeline; scale before RBF for stable features
            sc = StandardScaler(with_mean=True)
            Xtr = sc.fit_transform(Xtr)
            Xte = sc.transform(Xte)

        est.fit(Xtr, y_train)
        y_pred = est.predict(Xte)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="binary", pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, average="binary", pos_label=1, zero_division=0)
        metrics[name] = {
            "accuracy": float(acc),
            "precision_poisonous": float(prec),
            "recall_poisonous": float(rec),
        }
        text_reports.append(f"\n=== {name} ===\n")
        text_reports.append(classification_report(y_test, y_pred, zero_division=0))

    return metrics, "".join(text_reports)


def main() -> None:
    X, y, feature_names, target_name = load_mushroom_data()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    (RESULTS_DIR / "dataset_info.txt").write_text(
        f"Target: {target_name}\n"
        f"Rows: {len(X)}, Features: {len(feature_names)}\n"
        f"Class balance (1=poisonous): {y.mean():.3f} poisonous\n",
        encoding="utf-8",
    )

    metrics, reports = evaluate_models(X, y, feature_names)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (RESULTS_DIR / "classification_reports.txt").write_text(reports, encoding="utf-8")

    print("Dataset target:", target_name)
    print("Metrics written to", RESULTS_DIR / "metrics.json")
    for name, m in metrics.items():
        print(f"{name}: acc={m['accuracy']:.4f} P={m['precision_poisonous']:.4f} R={m['recall_poisonous']:.4f}")


if __name__ == "__main__":
    main()
