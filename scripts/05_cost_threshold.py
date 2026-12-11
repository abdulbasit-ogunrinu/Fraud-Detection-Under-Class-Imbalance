"""Step 5 — cost-sensitive threshold optimisation, sensitivity and calibration.

All thresholds are selected on the validation set. The test set is used only to
report out-of-sample performance of the already-chosen policies.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import brier_score_loss, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (BASE_CFP, BASE_LOSS_FACTOR, CFP_GRID,  # noqa: E402
                        COST_SCENARIOS, LOSS_FACTORS, OUT_MODEL, OUT_PRED,
                        OUT_TAB, STRATEGY_LABELS)
from src.cost import (bootstrap_metrics, bootstrap_optimal_threshold,  # noqa: E402
                      calibrate_isotonic, cost_at, exact_cost_curve,
                      expected_calibration_error, optimal_row,
                      reliability_table)
from src.modeling import best_f1_threshold  # noqa: E402
from src.plotting import PALETTE, save, set_style  # noqa: E402


def load_best() -> tuple[dict, dict, dict, dict]:
    with open(OUT_MODEL / "best_model.json", encoding="utf-8") as fh:
        best = json.load(fh)
    d = dict(np.load(OUT_PRED / f"{best['model']}__{best['strategy']}.npz"))
    return best, d, {"y": d["valid_y"], "p": d["valid_p"], "amount": d["valid_amount"]}, \
        {"y": d["test_y"], "p": d["test_p"], "amount": d["test_amount"]}


def policy_row(name: str, threshold: float, val: dict, test: dict,
               cfp: float, loss_factor: float) -> dict:
    v = cost_at(val["y"], val["p"], val["amount"], threshold, cfp, loss_factor)
    t = cost_at(test["y"], test["p"], test["amount"], threshold, cfp, loss_factor)
    row = {"policy": name, "threshold": threshold}
    for prefix, m in (("val", v), ("test", t)):
        for key in ("tp", "fp", "fn", "precision", "recall", "f1", "alert_rate_pct",
                    "fraud_loss", "alert_cost", "total_cost", "cost_per_1000_tx"):
            row[f"{prefix}_{key}"] = m[key]
    return row


def main() -> None:
    set_style()
    best, d, val, test = load_best()
    print(f"Selected model: {best['model']} / {best['strategy']}")

    # ---------------- 1. Cost-optimal thresholds across scenarios ----------------
    scenario_rows = []
    curves = {}
    for sc in COST_SCENARIOS:
        cfp, lf = sc["cfp"], sc["loss_factor"]
        curve = exact_cost_curve(val["y"], val["p"], val["amount"], cfp, lf)
        best_row = optimal_row(curve)
        threshold = float(best_row["threshold"])
        v = cost_at(val["y"], val["p"], val["amount"], threshold, cfp, lf)
        t = cost_at(test["y"], test["p"], test["amount"], threshold, cfp, lf)
        scenario_rows.append({
            "scenario": sc["name"], "cfp": cfp, "loss_factor": lf,
            "threshold": threshold,
            "val_precision": v["precision"], "val_recall": v["recall"],
            "val_fp": v["fp"], "val_fn": v["fn"], "val_alert_rate_pct": v["alert_rate_pct"],
            "val_fraud_loss": v["fraud_loss"], "val_alert_cost": v["alert_cost"],
            "val_total_cost": v["total_cost"],
            "test_precision": t["precision"], "test_recall": t["recall"],
            "test_fp": t["fp"], "test_fn": t["fn"], "test_alert_rate_pct": t["alert_rate_pct"],
            "test_fraud_loss": t["fraud_loss"], "test_alert_cost": t["alert_cost"],
            "test_total_cost": t["total_cost"],
            "test_cost_per_1000_tx": t["cost_per_1000_tx"],
        })
        curves[sc["name"]] = curve
    scen_df = pd.DataFrame(scenario_rows)
    scen_df.to_csv(OUT_TAB / "cost_threshold_scenarios.csv", index=False)

    base_sc = scen_df[scen_df.scenario == "cfp25_loss1p0"].iloc[0]
    t_star = float(base_sc.threshold)
    with open(OUT_TAB / "chosen_threshold.json", "w", encoding="utf-8") as fh:
        json.dump({"threshold": t_star, "cfp": BASE_CFP,
                   "loss_factor": BASE_LOSS_FACTOR,
                   "model": best["model"], "strategy": best["strategy"],
                   "val_pr_auc": best["val_pr_auc"]}, fh, indent=2)
    print(f"\nBase-scenario optimal threshold: {t_star:.4f}")
    print(f"  validation: recall {base_sc.val_recall:.3f}, precision {base_sc.val_precision:.3f}, "
          f"cost ${base_sc.val_total_cost:,.0f}")
    print(f"  test:       recall {base_sc.test_recall:.3f}, precision {base_sc.test_precision:.3f}, "
          f"cost ${base_sc.test_total_cost:,.0f}")

    # ---------------- 2. Policy comparison at default vs cost-optimal ----------------
    f1_t, _ = best_f1_threshold(val["y"], val["p"])
    n_test = len(test["y"])
    no_alert_cost = float(test["amount"][test["y"] == 1].sum()) * BASE_LOSS_FACTOR
    policies = pd.DataFrame([
        {"policy": "Do not investigate any transaction (no alerts)", "threshold": np.nan,
         "test_fp": 0, "test_fn": int(test["y"].sum()), "test_precision": np.nan,
         "test_recall": 0.0, "test_alert_rate_pct": 0.0,
         "test_fraud_loss": no_alert_cost, "test_alert_cost": 0.0,
         "test_total_cost": no_alert_cost,
         "test_cost_per_1000_tx": 1000 * no_alert_cost / n_test},
        {"policy": "Flag every transaction (maximum alerts)", "threshold": 0.0,
         "test_fp": int((test["y"] == 0).sum()), "test_fn": 0, "test_precision": float(test["y"].mean()),
         "test_recall": 1.0, "test_alert_rate_pct": 100.0,
         "test_fraud_loss": 0.0, "test_alert_cost": BASE_CFP * n_test,
         "test_total_cost": BASE_CFP * n_test,
         "test_cost_per_1000_tx": BASE_CFP * 1000},
    ])
    for name, thr in [("Default threshold 0.50", 0.50),
                      ("F1-optimal threshold (validation)", f1_t),
                      ("Cost-optimal threshold (validation)", t_star)]:
        policies = pd.concat([policies, pd.DataFrame([
            policy_row(name, thr, val, test, BASE_CFP, BASE_LOSS_FACTOR)])],
            ignore_index=True)
    policies.to_csv(OUT_TAB / "policy_comparison.csv", index=False)
    print("\nPolicy comparison (test):")
    print(policies[["policy", "threshold", "test_precision", "test_recall",
                    "test_fp", "test_fn", "test_total_cost"]].to_string(index=False))

    # ---------------- 3. Cost vs threshold figure ----------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = sns.color_palette("rocket", len(CFP_GRID))
    ax = axes[0]
    for color, cfp in zip(colors, CFP_GRID):
        sc = f"cfp{int(cfp)}_loss1p0"
        curve = curves[sc]
        sample = curve.iloc[:: max(1, len(curve) // 700)]
        ax.plot(sample["threshold"], sample["total_cost"] / 1000, lw=1.7,
                color=color, label=f"C_FP = ${cfp:.0f}")
        b = optimal_row(curve)
        ax.scatter(b["threshold"], b["total_cost"] / 1000, s=32, color=color,
                   edgecolor="white", zorder=5)
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Estimated total cost (thousand $)")
    ax.set_title("(a) Varying false-alarm cost (loss factor = 1.0)")
    ax.legend(fontsize=8.5, title="False-alarm cost")
    ax.set_xlim(0, 1)

    ax = axes[1]
    colors = {0.5: "#4C72B0", 1.0: "#C44E52", 1.5: "#55A868"}
    for lf, color in colors.items():
        cfp = BASE_CFP
        curve = exact_cost_curve(val["y"], val["p"], val["amount"], cfp, lf)
        sample = curve.iloc[:: max(1, len(curve) // 700)]
        ax.plot(sample["threshold"], sample["total_cost"] / 1000, lw=1.8,
                color=color, label=f"Loss factor = {lf:.1f}")
        b = optimal_row(curve)
        ax.scatter(b["threshold"], b["total_cost"] / 1000, s=32, color=color,
                   edgecolor="white", zorder=5)
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Estimated total cost (thousand $)")
    ax.set_title(f"(b) Varying loss factor (C_FP = ${BASE_CFP:.0f})")
    ax.legend(fontsize=9, title="Loss multiplier")
    ax.set_xlim(0, 1)
    fig.suptitle("Figure 10 — Estimated total cost versus classification threshold (validation)")
    save(fig, "fig10_cost_vs_threshold.png")

    # ---------------- 4. Threshold trade-off figure ----------------
    grid = np.linspace(0.001, 0.99, 400)
    rows = [cost_at(val["y"], val["p"], val["amount"], t, BASE_CFP, BASE_LOSS_FACTOR)
            for t in grid]
    trade = pd.DataFrame(rows)
    trade["threshold"] = grid
    trade.to_csv(OUT_TAB / "threshold_tradeoff_validation.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    ax.plot(trade["threshold"], trade["precision"], color="#4C72B0", lw=2, label="Precision")
    ax.plot(trade["threshold"], trade["recall"], color="#C44E52", lw=2, label="Recall")
    ax.plot(trade["threshold"], trade["f1"], color="#55A868", lw=2, label="F1")
    ax.plot(trade["threshold"], trade["alert_rate_pct"] / 100, color="#8172B3",
            lw=1.6, ls="--", label="Alert rate (share of all transactions)")
    ax.axvline(t_star, color=PALETTE["accent"], ls="--", lw=1.6,
               label=f"Cost-optimal threshold ({t_star:.3f})")
    ax.axvline(0.5, color=PALETTE["neutral"], ls=":", lw=1.4, label="Default threshold (0.50)")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Metric value")
    ax.set_title("Figure 11 — Precision, recall and alert volume trade-off (validation)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right", fontsize=8.5)
    save(fig, "fig11_threshold_tradeoff.png")

    # ---------------- 5. Confusion matrices on test ----------------
    from sklearn.metrics import confusion_matrix
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, (name, thr) in zip(axes, [
            ("Default threshold 0.50", 0.50),
            (f"Cost-optimal threshold {t_star:.3f}", t_star)]):
        m = cost_at(test["y"], test["p"], test["amount"], thr, BASE_CFP, BASE_LOSS_FACTOR)
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
                    xticklabels=["Predicted legit", "Predicted fraud"],
                    yticklabels=["Actual legit", "Actual fraud"], ax=ax,
                    annot_kws={"size": 12})
        ax.set_title(f"{name}\nRecall {m['recall']:.1%} | Precision {m['precision']:.1%} | "
                     f"Cost ${m['total_cost']:,.0f}")
    fig.suptitle("Figure 12 — Test-set confusion matrices: default versus cost-optimal threshold")
    save(fig, "fig12_confusion_matrices.png")

    # ---------------- 6. Calibration ----------------
    calibrated_test, iso = calibrate_isotonic(val["y"], val["p"], test["p"])
    calibrated_val = iso.predict(val["p"])
    rel_val = reliability_table(val["y"], val["p"])
    rel_test = reliability_table(test["y"], test["p"])
    rel_test_cal = reliability_table(test["y"], calibrated_test)
    rel_val_cal = reliability_table(val["y"], calibrated_val)
    for name, tab in [("validation_raw", rel_val), ("validation_isotonic", rel_val_cal),
                      ("test_raw", rel_test), ("test_isotonic", rel_test_cal)]:
        tab.assign(dataset=name).to_csv(OUT_TAB / f"calibration_{name}.csv", index=False)

    cal_metrics = pd.DataFrame([
        {"dataset": "validation", "version": "raw",
         "brier": brier_score_loss(val["y"], val["p"]),
         "ece": expected_calibration_error(rel_val),
         "mean_predicted": val["p"].mean(), "observed_rate": val["y"].mean()},
        {"dataset": "validation", "version": "isotonic",
         "brier": brier_score_loss(val["y"], calibrated_val),
         "ece": expected_calibration_error(rel_val_cal),
         "mean_predicted": calibrated_val.mean(), "observed_rate": val["y"].mean()},
        {"dataset": "test", "version": "raw",
         "brier": brier_score_loss(test["y"], test["p"]),
         "ece": expected_calibration_error(rel_test),
         "mean_predicted": test["p"].mean(), "observed_rate": test["y"].mean()},
        {"dataset": "test", "version": "isotonic",
         "brier": brier_score_loss(test["y"], calibrated_test),
         "ece": expected_calibration_error(rel_test_cal),
         "mean_predicted": calibrated_test.mean(), "observed_rate": test["y"].mean()},
    ])
    cal_metrics.to_csv(OUT_TAB / "calibration_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (title, raw_tab, cal_tab) in zip(axes, [
            ("Validation", rel_val, rel_val_cal),
            ("Test", rel_test, rel_test_cal)]):
        ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["neutral"], lw=1, label="Perfect calibration")
        ax.plot(raw_tab["mean_predicted"], raw_tab["observed_rate"], "o-",
                color="#C44E52", lw=1.7, ms=5, label="Raw scores")
        ax.plot(cal_tab["mean_predicted"], cal_tab["observed_rate"], "s-",
                color="#4C72B0", lw=1.7, ms=5, label="Isotonic calibration")
        ax.set_xlabel("Mean predicted fraud probability")
        ax.set_ylabel("Observed fraud rate")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
    fig.suptitle("Figure 14 — Probability calibration: resampling and class weights distort scores")
    save(fig, "fig14_calibration.png")

    # Probability interpretation at the operating point.
    alert_mask = test["p"] >= t_star
    prob_table = pd.DataFrame([
        {"view": "raw mean score of alerts", "value": float(test["p"][alert_mask].mean())},
        {"view": "isotonic mean score of alerts", "value": float(calibrated_test[alert_mask].mean())},
        {"view": "observed precision (fraud rate) of alerts",
         "value": float(test["y"][alert_mask].mean())},
        {"view": "overall test prevalence", "value": float(test["y"].mean())},
    ])
    prob_table.to_csv(OUT_TAB / "probability_interpretation.csv", index=False)

    # ---------------- 7. Cost sensitivity: optimal threshold vs C_FP ----------------
    sens_rows = []
    unit_curve = exact_cost_curve(val["y"], val["p"], val["amount"], cfp=1.0, loss_factor=1.0)
    for cfp in np.unique(np.round(np.geomspace(1, 200, 25), 2)):
        for lf in [0.5, 1.0, 1.5, 2.0]:
            cost = lf * unit_curve["fraud_loss"] + cfp * unit_curve["fp"]
            j = int(cost.idxmin())
            sens_rows.append({"cfp": float(cfp), "loss_factor": lf,
                              "optimal_threshold": float(unit_curve.loc[j, "threshold"]),
                              "min_cost": float(cost.loc[j]),
                              "recall": float(unit_curve.loc[j, "recall"]),
                              "precision": float(unit_curve.loc[j, "precision"])})
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(OUT_TAB / "threshold_cost_sensitivity.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for lf, color in zip([0.5, 1.0, 1.5, 2.0], ["#55A868", "#4C72B0", "#DD8452", "#C44E52"]):
        sub = sens[sens.loss_factor == lf]
        ax.plot(sub["cfp"], sub["optimal_threshold"], "o-", ms=3.5, lw=1.6,
                color=color, label=f"Loss factor = {lf}")
    ax.set_xscale("log")
    ax.set_xlabel("Assumed cost per false-positive alert, C_FP ($, log scale)")
    ax.set_ylabel("Cost-minimising threshold")
    ax.set_title("Figure 13 — How the optimal threshold responds to cost assumptions (validation)")
    ax.legend(title="Fraud-loss multiplier", fontsize=8.5)
    save(fig, "fig13_threshold_sensitivity.png")

    # ---------------- 8. Bootstrap uncertainty ----------------
    boot = bootstrap_optimal_threshold(val["y"], val["p"], val["amount"],
                                       BASE_CFP, BASE_LOSS_FACTOR, n_boot=200)
    boot.to_csv(OUT_TAB / "threshold_bootstrap.csv", index=False)
    bsum = pd.DataFrame([{
        "n_boot": len(boot),
        "threshold_mean": boot["threshold"].mean(),
        "threshold_median": boot["threshold"].median(),
        "threshold_p05": boot["threshold"].quantile(.05),
        "threshold_p95": boot["threshold"].quantile(.95),
        "cost_mean": boot["total_cost"].mean(),
        "cost_p05": boot["total_cost"].quantile(.05),
        "cost_p95": boot["total_cost"].quantile(.95),
        "recall_mean": boot["recall"].mean(),
        "recall_p05": boot["recall"].quantile(.05),
        "recall_p95": boot["recall"].quantile(.95),
    }])
    bsum.to_csv(OUT_TAB / "threshold_bootstrap_summary.csv", index=False)
    print("\nThreshold bootstrap (base scenario):")
    print(bsum.to_string(index=False))

    test_boot = bootstrap_metrics(test["y"], test["p"], test["amount"], t_star,
                                  BASE_CFP, BASE_LOSS_FACTOR, n_boot=1000)
    test_boot.to_csv(OUT_TAB / "bootstrap_test_metrics.csv", index=False)

    # Point estimates on the full test set; intervals from the bootstrap spread.
    from sklearn.metrics import average_precision_score, roc_auc_score
    point_cost = cost_at(test["y"], test["p"], test["amount"], t_star,
                         BASE_CFP, BASE_LOSS_FACTOR)
    point = {
        "pr_auc": average_precision_score(test["y"], test["p"]),
        "roc_auc": roc_auc_score(test["y"], test["p"]),
        "precision": point_cost["precision"], "recall": point_cost["recall"],
        "f1": point_cost["f1"], "fp": point_cost["fp"], "fn": point_cost["fn"],
        "total_cost": point_cost["total_cost"],
    }
    ci = pd.DataFrame([
        {"metric": k,
         "estimate": float(v),
         "ci_low": float(test_boot[k].quantile(0.025)),
         "ci_high": float(test_boot[k].quantile(0.975))}
        for k, v in point.items()
    ])
    ci.to_csv(OUT_TAB / "test_metrics_ci.csv", index=False)
    print("\nTest metrics with 95% bootstrap CI:")
    print(ci.to_string(index=False))

    # ---------------- 9. PR curve data at test (for report) ----------------
    prec, rec, thr = precision_recall_curve(test["y"], test["p"])
    pr = pd.DataFrame({"precision": prec[:-1], "recall": rec[:-1], "threshold": thr})
    pr.to_csv(OUT_TAB / "test_pr_curve.csv", index=False)

    print("\nCost analysis complete.")


if __name__ == "__main__":
    main()
