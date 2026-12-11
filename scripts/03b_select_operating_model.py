"""Step 3b — choose the operating model by validation cost among PR-AUC finalists.

The PR-AUC ranking identifies the configurations that rank fraud well.  Because
the top configurations are statistically indistinguishable, the operating model
is chosen by the *validation* cost under the base scenario.  The test set is not
used for this choice.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (BASE_CFP, BASE_LOSS_FACTOR, FEATURES, MODEL_LABELS,  # noqa: E402
                        OUT_MODEL, OUT_PRED, OUT_TAB, SEED, STRATEGY_LABELS,
                        TARGET)
from src.cost import cost_at, exact_cost_curve, optimal_row  # noqa: E402
from src.data import load_split  # noqa: E402
from src.modeling import fit_predict  # noqa: E402

TIE_BAND = 0.005  # PR-AUC points regarded as indistinguishable


def main() -> None:
    comp = pd.read_csv(OUT_TAB / "model_comparison.csv")
    rows = []
    for _, r in comp.iterrows():
        label = f"{r.model}__{r.strategy}"
        d = np.load(OUT_PRED / f"{label}.npz")
        curve = exact_cost_curve(d["valid_y"], d["valid_p"], d["valid_amount"],
                                 BASE_CFP, BASE_LOSS_FACTOR)
        best = optimal_row(curve)
        t = float(best.threshold)
        test = cost_at(d["test_y"], d["test_p"], d["test_amount"], t,
                       BASE_CFP, BASE_LOSS_FACTOR)
        rows.append({
            "model": r.model, "model_label": MODEL_LABELS[r.model],
            "strategy": r.strategy, "strategy_label": STRATEGY_LABELS[r.strategy],
            "val_pr_auc": r.val_pr_auc,
            "val_optimal_threshold": t,
            "val_total_cost": float(best.total_cost),
            "val_tp": int(best.tp), "val_fp": int(best.fp), "val_fn": int(best.fn),
            "val_precision": float(best.precision), "val_recall": float(best.recall),
            "test_total_cost_at_val_threshold": test["total_cost"],
            "test_recall_at_val_threshold": test["recall"],
            "test_precision_at_val_threshold": test["precision"],
            "test_fp_at_val_threshold": test["fp"],
        })
    costs = pd.DataFrame(rows)
    best_pr = costs["val_pr_auc"].max()
    costs["pr_auc_finalist"] = costs["val_pr_auc"] >= best_pr - TIE_BAND
    costs = costs.sort_values(["pr_auc_finalist", "val_total_cost"],
                              ascending=[False, True]).reset_index(drop=True)
    costs.to_csv(OUT_TAB / "model_cost_comparison.csv", index=False)

    finalists = costs[costs["pr_auc_finalist"]]
    chosen = finalists.sort_values("val_total_cost").iloc[0]
    print(f"PR-AUC winner: {costs.sort_values('val_pr_auc', ascending=False).iloc[0].model_label} / "
          f"{costs.sort_values('val_pr_auc', ascending=False).iloc[0].strategy_label}")
    print(f"Validation-cost winner among finalists: {chosen.model_label} / {chosen.strategy_label}")
    print(f"  val PR-AUC {chosen.val_pr_auc:.4f} | threshold {chosen.val_optimal_threshold:.3f} | "
          f"val cost ${chosen.val_total_cost:,.0f}")

    pr_winner = costs.sort_values("val_pr_auc", ascending=False).iloc[0]
    with open(OUT_MODEL / "pr_auc_winner.json", "w", encoding="utf-8") as fh:
        json.dump({
            "model": pr_winner.model, "strategy": pr_winner.strategy,
            "val_pr_auc": float(pr_winner.val_pr_auc),
            "test_pr_auc": float(comp[(comp.model == pr_winner.model)
                                      & (comp.strategy == pr_winner.strategy)].test_pr_auc.iloc[0]),
        }, fh, indent=2)

    # Refit the chosen operating model on the full training set and persist it.
    train = load_split("train")
    X = train[FEATURES].to_numpy(dtype=np.float32)
    y = train[TARGET].to_numpy(dtype=np.int8)
    model, scaler, _ = fit_predict(X, y, X[:5], chosen.model, chosen.strategy, seed=SEED)
    joblib.dump({
        "model": model, "scaler": scaler,
        "model_name": chosen.model, "strategy": chosen.strategy,
        "features": FEATURES, "val_pr_auc": float(chosen.val_pr_auc),
        "val_total_cost": float(chosen.val_total_cost), "seed": SEED,
    }, OUT_MODEL / "best_model.joblib")

    with open(OUT_MODEL / "best_model.json", "w", encoding="utf-8") as fh:
        json.dump({
            "model": chosen.model, "strategy": chosen.strategy,
            "selection_metric": "minimum validation total cost among PR-AUC finalists",
            "tie_band_pr_auc": TIE_BAND,
            "val_pr_auc": float(chosen.val_pr_auc),
            "val_total_cost": float(chosen.val_total_cost),
            "val_threshold": float(chosen.val_optimal_threshold),
            "val_roc_auc": float(comp[(comp.model == chosen.model)
                                      & (comp.strategy == chosen.strategy)].val_roc_auc.iloc[0]),
            "test_pr_auc": float(comp[(comp.model == chosen.model)
                                      & (comp.strategy == chosen.strategy)].test_pr_auc.iloc[0]),
            "train_rows": int(len(train)), "train_frauds": int(y.sum()),
            "pr_auc_winner": {
                "model": pr_winner.model, "strategy": pr_winner.strategy,
                "val_pr_auc": float(pr_winner.val_pr_auc),
            },
            "features": FEATURES,
        }, fh, indent=2)
    print("Saved operating model bundle and metadata.")


if __name__ == "__main__":
    main()
