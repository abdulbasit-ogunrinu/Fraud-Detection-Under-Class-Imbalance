"""Step 6 — top-k alert prioritisation for limited investigation capacity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import OUT_MODEL, OUT_PRED, OUT_TAB  # noqa: E402
from src.cost import alerts_to_capture, topk_table  # noqa: E402
from src.plotting import PALETTE, save, set_style  # noqa: E402


def main() -> None:
    set_style()
    with open(OUT_MODEL / "best_model.json", encoding="utf-8") as fh:
        best = json.load(fh)
    d = dict(np.load(OUT_PRED / f"{best['model']}__{best['strategy']}.npz"))
    y, p, amount, time_s = d["test_y"], d["test_p"], d["test_amount"], d["test_time"]
    n = len(y)
    prevalence = y.mean()
    span_days = (time_s.max() - time_s.min()) / 86400.0

    table = topk_table(y, p, amount, ks=[10, 50, 100],
                       fracs=[0.001, 0.01])
    table["alerts_per_day_equivalent"] = table["k"] / max(span_days, 1e-9)
    table["random_frauds_expected"] = table["k"] * prevalence
    table["extra_frauds_vs_random"] = table["frauds_caught"] - table["random_frauds_expected"]
    table.to_csv(OUT_TAB / "topk_performance.csv", index=False)
    print(table.to_string(index=False))

    capture = alerts_to_capture(y, p, targets=(0.5, 0.8, 0.9))
    capture["alerts_per_day_equivalent"] = capture["alerts_needed"] / max(span_days, 1e-9)
    capture.to_csv(OUT_TAB / "alerts_to_capture.csv", index=False)
    print("\nAlerts needed to reach recall targets:")
    print(capture.to_string(index=False))

    # ---------------- Figure 15: precision@k and capture curve ----------------
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    ks = np.unique(np.round(np.geomspace(1, min(5000, n), 180)).astype(int))
    prec_k, rec_k = [], []
    cum = np.cumsum(ys)
    total = ys.sum()
    for k in ks:
        prec_k.append(cum[k - 1] / k)
        rec_k.append(cum[k - 1] / total)
    prec_k, rec_k = np.array(prec_k), np.array(rec_k)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(ks, prec_k, color="#C44E52", lw=2, label="Model precision@k")
    ax.axhline(prevalence, color=PALETTE["neutral"], ls="--", lw=1.2,
               label=f"Random alerts ({prevalence:.4f})")
    for k in [10, 50, 100]:
        i = int(np.searchsorted(ks, k))
        ax.scatter(k, prec_k[min(i, len(ks) - 1)], color="#C44E52", s=40,
                   edgecolor="white", zorder=5)
        ax.annotate(f"k={k}\n{prec_k[min(i, len(ks)-1)]:.1%}",
                    xy=(k, prec_k[min(i, len(ks) - 1)]),
                    xytext=(k * 1.35, prec_k[min(i, len(ks) - 1)] * 0.82),
                    fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlabel("Number of highest-risk transactions reviewed (log scale)")
    ax.set_ylabel("Precision (share fraudulent)")
    ax.set_title("(a) Precision of the highest-risk alerts")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1]
    share = ks / n
    ax.plot(100 * share, 100 * rec_k, color="#4C72B0", lw=2, label="Model")
    ax.plot([0, 100], [0, 100], ls="--", lw=1.1, color=PALETTE["neutral"],
            label="Random review")
    for k in [10, 50, 100]:
        i = min(int(np.searchsorted(ks, k)), len(ks) - 1)
        ax.scatter(100 * ks[i] / n, 100 * rec_k[i], color="#4C72B0", s=40,
                   edgecolor="white", zorder=5)
        ax.annotate(f"top {k}\n{rec_k[i]:.1%} of fraud",
                    xy=(100 * ks[i] / n, 100 * rec_k[i]),
                    xytext=(100 * ks[i] / n * 1.6, 100 * rec_k[i] * 0.72),
                    fontsize=8.5)
    ax.set_xlabel("Share of all transactions reviewed (%)")
    ax.set_ylabel("Share of all fraud cases captured (%)")
    ax.set_title("(b) Fraud captured by reviewing the top-ranked share")
    ax.set_ylim(0, 102)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Figure 15 — Top-k alert prioritisation on the test set")
    save(fig, "fig15_topk_alerts.png")

    meta = {
        "test_transactions": int(n), "test_frauds": int(y.sum()),
        "prevalence_pct": 100 * prevalence,
        "test_span_days": float(span_days),
        "top10_frauds": int(table.loc[table.alert_group == "Top 10", "frauds_caught"].iloc[0]),
        "top50_frauds": int(table.loc[table.alert_group == "Top 50", "frauds_caught"].iloc[0]),
        "top100_frauds": int(table.loc[table.alert_group == "Top 100", "frauds_caught"].iloc[0]),
    }
    with open(OUT_TAB / "topk_summary.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("\nTop-k analysis complete.")


if __name__ == "__main__":
    main()
