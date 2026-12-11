"""Model factories, resampling, training helpers and imbalanced-data metrics."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.config import (OVERSAMPLE_RATIO, SEED, SMOTE_K, SMOTE_RATIO,
                        UNDERSAMPLE_RATIO)
from src.data import fraud_weights


def resample(X: np.ndarray, y: np.ndarray, strategy: str,
             seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Apply a resampling strategy to TRAINING data only."""
    if strategy in ("none", "class_weight"):
        return X, y
    if strategy == "undersample":
        sampler = RandomUnderSampler(sampling_strategy=UNDERSAMPLE_RATIO,
                                     random_state=seed)
    elif strategy == "oversample":
        sampler = RandomOverSampler(sampling_strategy=OVERSAMPLE_RATIO,
                                    random_state=seed)
    elif strategy == "smote":
        sampler = SMOTE(sampling_strategy=SMOTE_RATIO, k_neighbors=SMOTE_K,
                        random_state=seed)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return sampler.fit_resample(X, y)


def make_model(model_name: str, strategy: str, y_train: np.ndarray,
               seed: int = SEED) -> Any:
    weighted = strategy == "class_weight"
    spw = fraud_weights(y_train) if weighted else 1.0
    if model_name == "logistic":
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=3000,
                                  class_weight="balanced" if weighted else None,
                                  random_state=seed)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2,
            max_features="sqrt", n_jobs=-1,
            class_weight="balanced_subsample" if weighted else None,
            random_state=seed)
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.8, min_child_weight=1,
            reg_lambda=1.0, tree_method="hist", eval_metric="aucpr",
            scale_pos_weight=spw, n_jobs=-1, random_state=seed,
            verbosity=0)
    if model_name == "lightgbm":
        return LGBMClassifier(
            n_estimators=600, learning_rate=0.05, num_leaves=31,
            min_child_samples=20, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=spw, n_jobs=-1, random_state=seed,
            verbose=-1)
    raise ValueError(f"Unknown model: {model_name}")


def fit_predict(X_train: np.ndarray, y_train: np.ndarray,
                X_eval: np.ndarray, model_name: str, strategy: str,
                seed: int = SEED, scale: bool | None = None
                ) -> tuple[Any, np.ndarray | None, np.ndarray]:
    """Fit one model configuration and return (model, scaler, eval probabilities)."""
    if scale is None:
        scale = model_name == "logistic"

    if scale:
        scaler = StandardScaler().fit(X_train)
        Xtr = scaler.transform(X_train)
        Xev = scaler.transform(X_eval)
    else:
        scaler = None
        Xtr, Xev = X_train, X_eval

    Xtr, ytr = resample(Xtr, y_train, strategy, seed=seed)
    model = make_model(model_name, strategy, ytr, seed=seed)
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xev)[:, 1]
    return model, scaler, proba


def best_f1_threshold(y: np.ndarray, p: np.ndarray,
                      grid: np.ndarray | None = None) -> tuple[float, float]:
    grid = np.linspace(0.01, 0.99, 197) if grid is None else grid
    f1s = np.array([f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid])
    i = int(np.argmax(f1s))
    return float(grid[i]), float(f1s[i])


def metrics_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "false_positive_rate": fp / (tn + fp) if (tn + fp) else np.nan,
        "alert_rate_pct": 100 * (tp + fp) / len(y),
    }


def full_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
    }
    out.update(metrics_at(y, p, 0.5))
    out["best_f1"], out["best_f1_threshold"] = best_f1_threshold(y, p)
    return out


def run_configuration(X_train: np.ndarray, y_train: np.ndarray,
                      splits: dict[str, tuple[np.ndarray, np.ndarray]],
                      model_name: str, strategy: str,
                      seed: int = SEED
                      ) -> tuple[dict, Any, np.ndarray | None, float]:
    """Fit on train, score every evaluation split, return metrics and model."""
    t0 = time.perf_counter()
    model, scaler, _ = fit_predict(
        X_train, y_train, X_train[:5], model_name, strategy, seed=seed)
    fit_seconds = time.perf_counter() - t0

    results = {}
    for split_name, (X, y) in splits.items():
        p = model.predict_proba(scaler.transform(X) if scaler is not None else X)[:, 1]
        results[split_name] = {"y": y, "p": p, "metrics": full_metrics(y, p)}
    return results, model, scaler, fit_seconds


def cv_configuration(X_train: np.ndarray, y_train: np.ndarray,
                     model_name: str, strategy: str, folds: int = 5,
                     seed: int = SEED) -> dict:
    """Stratified k-fold CV with resampling applied inside each training fold."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for k, (tr, te) in enumerate(skf.split(X_train, y_train), start=1):
        _, _, p = fit_predict(X_train[tr], y_train[tr], X_train[te],
                              model_name, strategy, seed=seed)
        row = {"fold": k, "pr_auc": average_precision_score(y_train[te], p),
               "roc_auc": roc_auc_score(y_train[te], p)}
        rows.append(row)
        print(f"    fold {k}: PR-AUC {row['pr_auc']:.4f}  ROC-AUC {row['roc_auc']:.4f}")
    df = pd.DataFrame(rows)
    return {"model": model_name, "strategy": strategy,
            "folds": folds,
            "pr_auc_mean": df["pr_auc"].mean(), "pr_auc_sd": df["pr_auc"].std(ddof=1),
            "roc_auc_mean": df["roc_auc"].mean(), "roc_auc_sd": df["roc_auc"].std(ddof=1),
            "pr_auc_folds": ";".join(f"{v:.4f}" for v in df["pr_auc"])}
