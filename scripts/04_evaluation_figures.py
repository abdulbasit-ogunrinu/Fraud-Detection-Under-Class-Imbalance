"""Step 4 — model comparison figures: PR/ROC curves, PR-AUC heatmap, score overlap."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (BASE_CFP, BASE_LOSS_FACTOR, MODEL_LABELS, MODELS,  # noqa: E402
                        OUT_MODEL, OUT_PRED, OUT_TAB, STRATEGIES,
                        STRATEGY_LABELS)
from src.cost import exact_cost_curve, optimal_row  # noqa: E402
from src.plotting import (MODEL_COLORS, PALETTE, STRATEGY_COLORS, save,  # noqa: E402
                          set_style)


def load_preds(model: str, strategy: str) -> dict:
    return dict(np.load(OUT_PRED / f"{model}__{strategy}.npz"))


def main() -> None:
    set_style()
    comp = pd.read_csv(OUT_TAB / "model_comparison.csv")
    with open(OUT_MODEL / "best_model.json", encoding="utf-8") as fh:
        best = json.load(fh)
    bm, bs = best["model"], best["strategy"]

    base = load_preds(bm, bs)
    yv, pv = base["valid_y"], base["valid_p"]
    yt, pt = base["test_y"], base["test_p"]
    prevalence = yt.mean()

    # ---------------- Figure 6: PR curves ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    for model in MODELS:
        d = load_preds(model, bs)
        prec, rec, _ = precision_recall_curve(d["valid_y"], d["valid_p"])
        ap = comp[(comp.model == model) & (comp.strategy == bs)]["val_pr_auc"].iloc[0]
        ax.plot(rec, prec, lw=1.8, color=MODEL_COLORS[model],
                label=f"{MODEL_LABELS[model]} (AP {ap:.3f})")
    ax.axhline(prevalence, ls="--", lw=1, color=PALETTE["neutral"],
               label=f"No skill ({prevalence:.4f})")
    ax.set_xlabel("Recall (fraud detection rate)")
    ax.set_ylabel("Precision")
    ax.set_title(f"(a) Models — resampling: {STRATEGY_LABELS[bs]}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.legend(loc="upper right", fontsize=8.5)

    ax = axes[1]
    for strategy in STRATEGIES:
        d = load_preds(bm, strategy)
        prec, rec, _ = precision_recall_curve(d["valid_y"], d["valid_p"])
        ap = comp[(comp.model == bm) & (comp.strategy == strategy)]["val_pr_auc"].iloc[0]
        ax.plot(rec, prec, lw=1.8, color=STRATEGY_COLORS[strategy],
                label=f"{STRATEGY_LABELS[strategy]} (AP {ap:.3f})")
    ax.axhline(prevalence, ls="--", lw=1, color=PALETTE["neutral"],
               label=f"No skill ({prevalence:.4f})")
    ax.set_xlabel("Recall (fraud detection rate)")
    ax.set_ylabel("Precision")
    ax.set_title(f"(b) Imbalance strategies — model: {MODEL_LABELS[bm]}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Figure 6 — Precision–recall curves on the validation set")
    save(fig, "fig06_pr_curves.png")

    # ---------------- Figure 7: ROC curves ----------------
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    for model in MODELS:
        d = load_preds(model, bs)
        fpr, tpr, _ = roc_curve(d["valid_y"], d["valid_p"])
        auc = comp[(comp.model == model) & (comp.strategy == bs)]["val_roc_auc"].iloc[0]
        ax.plot(fpr, tpr, lw=1.8, color=MODEL_COLORS[model],
                label=f"{MODEL_LABELS[model]} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=PALETTE["neutral"])
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate (recall)")
    ax.set_title(f"Figure 7 — ROC curves by model ({STRATEGY_LABELS[bs]})")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "fig07_roc_curves.png")

    # ---------------- Figure 8: PR-AUC heatmap ----------------
    pivot = comp.pivot(index="model", columns="strategy", values="val_pr_auc")
    pivot = pivot.reindex(index=MODELS, columns=STRATEGIES)
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis",
                vmin=0.0, vmax=max(0.9, pivot.max().max() * 1.05),
                linewidths=.6, cbar_kws={"label": "Validation PR-AUC"}, ax=ax)
    ax.set_yticklabels([MODEL_LABELS[m] for m in pivot.index], rotation=0)
    ax.set_xticklabels([STRATEGY_LABELS[s] for s in pivot.columns], rotation=22, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Figure 8 — Validation PR-AUC across 20 model × strategy combinations")
    save(fig, "fig08_pr_auc_heatmap.png")

    # ---------------- Figure 9: score distributions ----------------
    curve = exact_cost_curve(yv, pv, base["valid_amount"], BASE_CFP, BASE_LOSS_FACTOR)
    opt_t = float(optimal_row(curve).threshold)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bins = np.linspace(0, 1, 60)
    ax.hist(pt[yt == 0], bins=bins, color=PALETTE["legit"], alpha=.65,
            label=f"Legitimate (n={int((yt==0).sum()):,})", log=True)
    ax.hist(pt[yt == 1], bins=bins, color=PALETTE["fraud"], alpha=.75,
            label=f"Fraud (n={int(yt.sum())})", log=True)
    ax.axvline(0.5, color=PALETTE["neutral"], ls=":", lw=1.4, label="Default threshold 0.50")
    ax.axvline(opt_t, color=PALETTE["accent"], ls="--", lw=1.6,
               label=f"Cost-optimal threshold {opt_t:.3f}")
    ax.set_xlabel("Predicted fraud probability")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title("Figure 9 — Score separation on the test set")
    ax.legend(loc="upper center", fontsize=8.5)
    save(fig, "fig09_score_distribution.png")

    # Persist the base optimal threshold for later scripts.
    with open(OUT_TAB / "base_optimal_threshold.json", "w", encoding="utf-8") as fh:
        json.dump({"threshold": opt_t, "cfp": BASE_CFP,
                   "loss_factor": BASE_LOSS_FACTOR}, fh, indent=2)
    print(f"Base cost-optimal validation threshold: {opt_t:.4f}")


if __name__ == "__main__":
    main()
