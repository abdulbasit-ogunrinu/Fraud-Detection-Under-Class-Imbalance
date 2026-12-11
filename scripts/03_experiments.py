"""Step 3 — compare models x imbalance strategies, then validate finalists with CV.

The validation set is used only for model/threshold selection. The test set is
scored here but is not inspected until the final evaluation stage.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (FEATURES, MODELS, MODEL_LABELS, OUT_LOG, OUT_MODEL,  # noqa: E402
                        OUT_PRED, OUT_TAB, SEED, STRATEGIES, STRATEGY_LABELS,
                        TARGET)
from src.data import load_split  # noqa: E402
from src.modeling import (cv_configuration, metrics_at,  # noqa: E402
                          run_configuration)


def main() -> None:
    train = load_split("train")
    valid = load_split("valid")
    test = load_split("test")

    X_train = train[FEATURES].to_numpy(dtype=np.float32)
    y_train = train[TARGET].to_numpy(dtype=np.int8)
    X_valid = valid[FEATURES].to_numpy(dtype=np.float32)
    y_valid = valid[TARGET].to_numpy(dtype=np.int8)
    X_test = test[FEATURES].to_numpy(dtype=np.float32)
    y_test = test[TARGET].to_numpy(dtype=np.int8)

    print(f"Train {X_train.shape}, valid {X_valid.shape}, test {X_test.shape}")

    rows = []
    preds = {}
    overall_t0 = time.perf_counter()

    for strategy in STRATEGIES:
        for model_name in MODELS:
            label = f"{model_name}__{strategy}"
            t0 = time.perf_counter()
            print(f"[{label}] fitting ...", flush=True)
            results, model, scaler, fit_seconds = run_configuration(
                X_train, y_train,
                {"valid": (X_valid, y_valid), "test": (X_test, y_test)},
                model_name, strategy,
            )
            elapsed = time.perf_counter() - t0
            print(f"[{label}] done in {elapsed:.1f}s  "
                  f"val PR-AUC={results['valid']['metrics']['pr_auc']:.4f}  "
                  f"test PR-AUC={results['test']['metrics']['pr_auc']:.4f}", flush=True)

            vm, tm = results["valid"]["metrics"], results["test"]["metrics"]
            best_t = vm["best_f1_threshold"]
            vm_bt = metrics_at(y_valid, results["valid"]["p"], best_t)
            row = {
                "model": model_name, "model_label": MODEL_LABELS[model_name],
                "strategy": strategy, "strategy_label": STRATEGY_LABELS[strategy],
                "val_pr_auc": vm["pr_auc"], "val_roc_auc": vm["roc_auc"],
                "val_brier": vm["brier"],
                "val_precision_05": vm["precision"], "val_recall_05": vm["recall"],
                "val_f1_05": vm["f1"], "val_alerts_05_pct": vm["alert_rate_pct"],
                "val_best_f1": vm["best_f1"], "val_best_f1_threshold": best_t,
                "val_best_f1_precision": vm_bt["precision"],
                "val_best_f1_recall": vm_bt["recall"],
                "test_pr_auc": tm["pr_auc"], "test_roc_auc": tm["roc_auc"],
                "test_precision_05": tm["precision"], "test_recall_05": tm["recall"],
                "test_f1_05": tm["f1"],
                "fit_seconds": fit_seconds,
            }
            rows.append(row)

            np.savez_compressed(
                OUT_PRED / f"{label}.npz",
                valid_p=results["valid"]["p"].astype(np.float32),
                test_p=results["test"]["p"].astype(np.float32),
                valid_y=y_valid, test_y=y_test,
                valid_amount=valid["Amount"].to_numpy(dtype=np.float32),
                test_amount=test["Amount"].to_numpy(dtype=np.float32),
                valid_time=valid["Time"].to_numpy(dtype=np.float32),
                test_time=test["Time"].to_numpy(dtype=np.float32),
            )
            preds[label] = (model, scaler, row)

    comparison = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    comparison.to_csv(OUT_TAB / "model_comparison.csv", index=False)

    # Winner chosen strictly on validation PR-AUC.
    winner = comparison.iloc[0]
    best_label = f"{winner.model}__{winner.strategy}"
    print("\nBest configuration by validation PR-AUC:", best_label)
    print(f"  val PR-AUC {winner.val_pr_auc:.4f} | test PR-AUC {winner.test_pr_auc:.4f}")
    comparison.head(8).to_csv(OUT_TAB / "model_comparison_top.csv", index=False)

    # Save the selected model for interpretation and downstream analysis.
    model, scaler, _ = preds[best_label]
    joblib.dump({
        "model": model, "scaler": scaler, "model_name": winner.model,
        "strategy": winner.strategy, "features": FEATURES,
        "val_pr_auc": float(winner.val_pr_auc), "seed": SEED,
    }, OUT_MODEL / "best_model.joblib")
    with open(OUT_MODEL / "best_model.json", "w", encoding="utf-8") as fh:
        json.dump({
            "model": winner.model, "strategy": winner.strategy,
            "selection_metric": "validation PR-AUC",
            "val_pr_auc": float(winner.val_pr_auc),
            "val_roc_auc": float(winner.val_roc_auc),
            "test_pr_auc": float(winner.test_pr_auc),
            "train_rows": int(len(train)), "train_frauds": int(y_train.sum()),
            "features": FEATURES,
        }, fh, indent=2)

    # ---------- 5-fold CV on the three strongest configurations ----------
    top3 = comparison.head(3)[["model", "strategy", "val_pr_auc"]]
    top3.to_csv(OUT_TAB / "cv_selected_configs.csv", index=False)
    cv_rows = []
    for _, r in top3.iterrows():
        print(f"\nCV for {r.model} / {r.strategy}", flush=True)
        cv_rows.append(cv_configuration(X_train, y_train, r.model, r.strategy,
                                        folds=5, seed=SEED))
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(OUT_TAB / "cv_results.csv", index=False)
    print(cv_df.to_string(index=False))

    total = time.perf_counter() - overall_t0
    with open(OUT_LOG / "training_manifest.json", "w", encoding="utf-8") as fh:
        json.dump({
            "experiments": len(rows), "models": MODELS, "strategies": STRATEGIES,
            "total_seconds": total, "winner": best_label,
            "seed": SEED,
        }, fh, indent=2)
    print(f"\nAll experiments finished in {total/60:.1f} min")


if __name__ == "__main__":
    main()
