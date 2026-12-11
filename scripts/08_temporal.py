"""Step 8 — temporal robustness: chronological holdout and performance by day.

The main split is stratified random, which is standard for benchmarking but can
flatter a model because adjacent transactions are exchangeable.  Here the model
is retrained on the first 60 % of the timeline and tested on the final 20 %.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (BASE_CFP, BASE_LOSS_FACTOR, FEATURES, OUT_MODEL,  # noqa: E402
                        OUT_PRED, OUT_TAB, SEED, TARGET)
from src.cost import cost_at, exact_cost_curve, optimal_row  # noqa: E402
from src.data import CLEAN_PATH  # noqa: E402
from src.modeling import fit_predict  # noqa: E402
from src.plotting import PALETTE, save, set_style  # noqa: E402


def day_metrics(y, p, amount, threshold):
    c = cost_at(y, p, amount, threshold, BASE_CFP, BASE_LOSS_FACTOR)
    return {
        "n": len(y), "frauds": int(y.sum()), "prevalence_pct": 100 * y.mean(),
        "pr_auc": average_precision_score(y, p) if y.sum() else np.nan,
        "roc_auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
        "threshold": threshold, "precision": c["precision"], "recall": c["recall"],
        "fp": c["fp"], "fn": c["fn"], "total_cost": c["total_cost"],
        "cost_per_1000_tx": c["cost_per_1000_tx"],
    }


def main() -> None:
    set_style()
    with open(OUT_MODEL / "best_model.json", encoding="utf-8") as fh:
        best = json.load(fh)
    dm = dict(np.load(OUT_PRED / f"{best['model']}__{best['strategy']}.npz"))

    # ---------- chronological split ----------
    df = pd.read_csv(CLEAN_PATH).sort_values("Time").reset_index(drop=True)
    n = len(df)
    i1, i2 = int(0.60 * n), int(0.80 * n)
    tr, va, te = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    print("Chronological split:", [(len(x), int(x[TARGET].sum())) for x in (tr, va, te)])

    Xtr = tr[FEATURES].to_numpy(dtype=np.float32)
    ytr = tr[TARGET].to_numpy(dtype=np.int8)
    Xva = va[FEATURES].to_numpy(dtype=np.float32)
    yva = va[TARGET].to_numpy(dtype=np.int8)
    Xte = te[FEATURES].to_numpy(dtype=np.float32)
    yte = te[TARGET].to_numpy(dtype=np.int8)

    print("Training chronological model ...", flush=True)
    _, _, pva = fit_predict(Xtr, ytr, Xva, best["model"], best["strategy"], seed=SEED)
    model, scaler, pte = fit_predict(Xtr, ytr, Xte, best["model"], best["strategy"], seed=SEED)

    curve = exact_cost_curve(yva, pva, va["Amount"].to_numpy(), BASE_CFP, BASE_LOSS_FACTOR)
    t_chrono = float(optimal_row(curve).threshold)
    chrono_row = day_metrics(yte, pte, te["Amount"].to_numpy(), t_chrono)
    chrono_row.update({"model": best["model"], "strategy": best["strategy"],
                       "split": "chronological 60/20/20",
                       "train_frauds": int(ytr.sum()), "valid_frauds": int(yva.sum()),
                       "valid_optimal_threshold": t_chrono})

    # ---------- random split reference ----------
    random_row = day_metrics(dm["test_y"], dm["test_p"], dm["test_amount"],
                             float(json.load(open(OUT_TAB / "chosen_threshold.json"))["threshold"]))
    random_row.update({"model": best["model"], "strategy": best["strategy"],
                       "split": "stratified random 60/20/20"})
    comp = pd.DataFrame([random_row, chrono_row])
    comp.to_csv(OUT_TAB / "temporal_comparison.csv", index=False)
    print(comp[["split", "n", "frauds", "pr_auc", "roc_auc", "precision", "recall",
                "total_cost"]].to_string(index=False))

    # ---------- day-wise performance of the main model ----------
    time_test = dm["test_time"]
    day = (time_test >= 86400).astype(int)
    t_star = float(json.load(open(OUT_TAB / "chosen_threshold.json"))["threshold"])
    rows = []
    for d in sorted(np.unique(day)):
        m = day == d
        r = day_metrics(dm["test_y"][m], dm["test_p"][m], dm["test_amount"][m], t_star)
        r.update({"period": f"Day {d + 1}", "time_start_h": float(time_test[m].min() / 3600),
                  "time_end_h": float(time_test[m].max() / 3600)})
        rows.append(r)
    daywise = pd.DataFrame(rows)
    daywise.to_csv(OUT_TAB / "daywise_performance.csv", index=False)
    print("\nDay-wise (random test split):")
    print(daywise[["period", "n", "frauds", "pr_auc", "precision", "recall",
                   "total_cost"]].to_string(index=False))

    # ---------- figure ----------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    ax = axes[0]
    df["block_3h"] = (df["Time"] // (3 * 3600)).astype(int)
    blocks = df.groupby("block_3h").agg(n=(TARGET, "size"), frauds=(TARGET, "sum")).reset_index()
    ax.bar(blocks["block_3h"] * 3, blocks["n"] / 1000, width=2.6, color="#AFC6E9")
    ax.set_xlabel("Hour of timeline")
    ax.set_ylabel("Transactions per 3 h (thousands)")
    ax2 = ax.twinx()
    ax2.plot(blocks["block_3h"] * 3 + 1.5, blocks["frauds"], color=PALETTE["fraud"],
             marker="o", ms=3, lw=1.2)
    ax2.set_ylabel("Fraud cases", color=PALETTE["fraud"])
    ax2.tick_params(axis="y", colors=PALETTE["fraud"])
    ax2.grid(False)
    for x, lab in [(i1 / n * 48, "train | valid"), (i2 / n * 48, "valid | test")]:
        ax.axvline(x, color="#333333", ls="--", lw=1)
        ax.text(x + 0.5, ax.get_ylim()[1] * 0.88, lab, rotation=90, fontsize=7.5, va="top")
    ax.set_title("(a) Chronological split over 48 h")

    ax = axes[1]
    prec_r, rec_r, _ = precision_recall_curve(dm["test_y"], dm["test_p"])
    prec_c, rec_c, _ = precision_recall_curve(yte, pte)
    ax.plot(rec_r, prec_r, color="#4C72B0", lw=2,
            label=f"Random split (AP {random_row['pr_auc']:.3f})")
    ax.plot(rec_c, prec_c, color="#C44E52", lw=2,
            label=f"Chronological (AP {chrono_row['pr_auc']:.3f})")
    ax.axhline(yte.mean(), color=PALETTE["neutral"], ls="--", lw=1,
               label=f"No skill ({yte.mean():.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("(b) PR curves on later-period test data")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[2]
    x = np.arange(len(daywise))
    width = 0.26
    ax.bar(x - width, daywise["pr_auc"], width, color="#4C72B0", label="PR-AUC")
    ax.bar(x, daywise["recall"], width, color="#C44E52", label="Recall @ threshold")
    ax.bar(x + width, daywise["precision"], width, color="#55A868", label="Precision @ threshold")
    ax.set_xticks(x, [f"{p}\n({int(f)} frauds)" for p, f in
                      zip(daywise["period"], daywise["frauds"])])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Metric value")
    ax.set_title("(c) Performance by transaction day")
    ax.legend(fontsize=8.5)
    fig.suptitle("Figure 18 — Temporal robustness: chronological holdout and day-to-day variation")
    save(fig, "fig18_temporal_robustness.png")

    with open(OUT_TAB / "temporal_summary.json", "w", encoding="utf-8") as fh:
        json.dump({
            "chronological_threshold": t_chrono,
            "chronological_test_pr_auc": chrono_row["pr_auc"],
            "random_test_pr_auc": random_row["pr_auc"],
            "chronological_test_cost": chrono_row["total_cost"],
            "random_test_cost": random_row["total_cost"],
        }, fh, indent=2)
    print("\nTemporal analysis complete.")


if __name__ == "__main__":
    main()
