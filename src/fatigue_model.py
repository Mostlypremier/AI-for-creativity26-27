"""Train demonstrator models on explicitly synthetic aim-trainer data."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "outputs" / "models"
DATA_DIR = ROOT / "data"
FEATURES = [
    "reaction_ms",
    "mouse_jitter_px",
    "keystroke_latency_ms",
    "session_minute",
    "recent_error_rate",
]


def make_synthetic_data(
    n_samples: int = 6000, random_state: int = 2026
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create illustrative data; generated labels are not human observations."""
    rng = np.random.default_rng(random_state)
    session_minute = rng.uniform(0, 90, n_samples)
    latent_fatigue = np.clip(
        0.12 + 0.0065 * session_minute + rng.normal(0, 0.20, n_samples), 0, 1
    )
    reaction_ms = np.clip(
        rng.normal(300 + 190 * latent_fatigue, 65, n_samples), 100, 1600
    )
    mouse_jitter_px = np.clip(
        rng.normal(3.0 + 13.0 * latent_fatigue, 4.0, n_samples), 0, 60
    )
    keystroke_latency_ms = np.clip(
        rng.normal(240 + 180 * latent_fatigue, 55, n_samples), 80, 1400
    )
    recent_error_rate = np.clip(
        0.035 + 0.31 * latent_fatigue + rng.normal(0, 0.075, n_samples), 0, 1
    )

    fatigue_label = (latent_fatigue >= 0.57).astype(int)
    accuracy_logit = (
        2.45
        - 0.0030 * (reaction_ms - 300)
        - 0.075 * mouse_jitter_px
        - 0.0024 * (keystroke_latency_ms - 240)
        - 2.4 * recent_error_rate
    )
    hit_probability = 1 / (1 + np.exp(-accuracy_logit))
    accuracy_label = rng.binomial(1, hit_probability)
    features = np.column_stack(
        (
            reaction_ms,
            mouse_jitter_px,
            keystroke_latency_ms,
            session_minute,
            recent_error_rate,
        )
    )
    return features, accuracy_label, fatigue_label


def _evaluate(
    model: RandomForestClassifier, x_test: np.ndarray, y_test: np.ndarray
) -> dict[str, Any]:
    predictions = model.predict(x_test)
    positive_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(x_test)[:, positive_index]
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "majority_baseline_accuracy": float(
            max(np.mean(y_test == 0), np.mean(y_test == 1))
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }


def train_models(output_dir: Path = MODEL_DIR) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    features, accuracy_labels, fatigue_labels = make_synthetic_data()
    indices = np.arange(len(accuracy_labels))
    train_indices, test_indices = train_test_split(
        indices, test_size=0.25, random_state=42, stratify=fatigue_labels
    )
    x_train, x_test = features[train_indices], features[test_indices]
    metrics: dict[str, Any] = {}

    for name, labels in (
        ("accuracy", accuracy_labels),
        ("fatigue", fatigue_labels),
    ):
        model = RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            min_samples_leaf=5,
            class_weight=None if name == "accuracy" else "balanced",
            random_state=42,
            n_jobs=-1,
        )
        model.fit(x_train, labels[train_indices])
        metrics[name] = _evaluate(model, x_test, labels[test_indices])
        joblib.dump(model, output_dir / f"{name}_model.joblib", compress=3)

    metrics["data_note"] = (
        "Holdout metrics are from a synthetic simulation, not real players."
    )
    metrics["feature_order"] = FEATURES
    with (output_dir / "training_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    dataset_path = DATA_DIR / "synthetic_training_data.csv"
    with dataset_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(FEATURES + ["hit_label", "fatigue_label"])
        for row, hit, fatigue in zip(features, accuracy_labels, fatigue_labels):
            writer.writerow([*row.tolist(), int(hit), int(fatigue)])
    return metrics


def load_models(model_dir: Path = MODEL_DIR) -> tuple[Any, Any]:
    accuracy_path = model_dir / "accuracy_model.joblib"
    fatigue_path = model_dir / "fatigue_model.joblib"
    if not accuracy_path.exists() or not fatigue_path.exists():
        train_models(model_dir)
    return joblib.load(accuracy_path), joblib.load(fatigue_path)


def positive_probability(model: Any, feature_row: list[float]) -> float:
    positive_index = list(model.classes_).index(1)
    return float(model.predict_proba([feature_row])[0][positive_index])


if __name__ == "__main__":
    result = train_models()
    for name in ("accuracy", "fatigue"):
        print(
            f"{name.title()} model: "
            f"holdout accuracy={result[name]['accuracy']:.3f}, "
            f"balanced accuracy={result[name]['balanced_accuracy']:.3f}, "
            f"ROC-AUC={result[name]['roc_auc']:.3f}"
        )
    print(result["data_note"])
