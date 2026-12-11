"""Step 9 - assemble results tables and render the technical report (Markdown)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODEL_LABELS, STRATEGY_LABELS  # noqa: E402

TEMPLATE_PATH = ROOT / "report" / "technical_report_template.md"
MD_PATH = ROOT / "report" / "technical_report.md"
README_PATH = ROOT / "README.md"
TAB = ROOT / "outputs" / "tables"


def _md_table(df: pd.DataFrame, cols: list[tuple[str, str]],
              fmts: dict[str, str] | None = None) -> str:
    fmts = fmts or {}
    headers = [h for _, h in cols]
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for col, _ in cols:
            v = row[col]
            f = fmts.get(col)
            if f and pd.notna(v):
                cells.append(format(v, f))
            elif isinstance(v, float):
                cells.append("—" if pd.isna(v) else f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_tables() -> dict[str, str]:
    tables: dict[str, str] = {}
    comp = pd.read_csv(TAB / "model_comparison.csv")
    comp["model_label"] = comp["model"].map(MODEL_LABELS)
    comp["strategy_label"] = comp["strategy"].map(STRATEGY_LABELS)
    comp = comp.sort_values("val_pr_auc", ascending=False).reset_index(drop=True)
    comp.insert(0, "rank", range(1, len(comp) + 1))
    tables["MODEL_TABLE"] = _md_table(
        comp,
        [("rank", "#"), ("model_label", "Model"), ("strategy_label", "Strategy"),
         ("val_pr_auc", "Val PR-AUC"), ("val_roc_auc", "Val ROC-AUC"),
         ("val_precision_05", "Val prec @0.5"), ("val_recall_05", "Val rec @0.5"),
         ("test_pr_auc", "Test PR-AUC")],
        {"val_pr_auc": ".4f", "val_roc_auc": ".4f", "val_precision_05": ".3f",
         "val_recall_05": ".3f", "test_pr_auc": ".4f"},
    )

    cv = pd.read_csv(TAB / "cv_results.csv")
    cv["model_label"] = cv["model"].map(MODEL_LABELS)
    cv["strategy_label"] = cv["strategy"].map(STRATEGY_LABELS)
    cv["pr_auc"] = cv.apply(lambda r: f"{r.pr_auc_mean:.4f} ± {r.pr_auc_sd:.4f}", axis=1)
    cv["roc_auc"] = cv.apply(lambda r: f"{r.roc_auc_mean:.4f} ± {r.roc_auc_sd:.4f}", axis=1)
    tables["CV_TABLE"] = _md_table(
        cv, [("model_label", "Model"), ("strategy_label", "Strategy"),
             ("pr_auc", "CV PR-AUC (mean ± SD)"), ("roc_auc", "CV ROC-AUC (mean ± SD)")],
    )

    mc = pd.read_csv(TAB / "model_cost_comparison.csv")
    mc = mc.sort_values("val_total_cost").reset_index(drop=True)
    mc.insert(0, "rank", range(1, len(mc) + 1))
    mc["val_cost_s"] = mc["val_total_cost"].apply(lambda v: f"${v:,.0f}")
    mc["test_cost_s"] = mc["test_total_cost_at_val_threshold"].apply(lambda v: f"${v:,.0f}")
    mc["finalist_s"] = mc["pr_auc_finalist"].apply(lambda v: "Yes" if bool(v) else "No")
    tables["MODEL_COST_TABLE"] = _md_table(
        mc, [("rank", "#"), ("model_label", "Model"), ("strategy_label", "Strategy"),
             ("val_pr_auc", "Val PR-AUC"), ("val_optimal_threshold", "Val t*"),
             ("val_cost_s", "Val cost"), ("test_cost_s", "Test cost @ val t*"),
             ("finalist_s", "PR-AUC finalist")],
        {"val_pr_auc": ".4f", "val_optimal_threshold": ".3f"},
    )

    corr = pd.read_csv(TAB / "feature_class_correlation.csv").head(10)
    corr["direction"] = corr["corr_with_class"].apply(lambda v: "Higher values → less fraud" if v < 0
                                                       else "Higher values → more fraud")
    tables["CORR_TABLE"] = _md_table(
        corr, [("feature", "Feature"), ("corr_with_class", "Correlation with fraud"),
               ("direction", "Direction")],
        {"corr_with_class": "+.3f"},
    )

    bands = pd.read_csv(TAB / "fraud_by_amount_band.csv")
    bands.columns = ["amount_band", "transactions", "frauds", "fraud_rate_pct"]
    tables["BAND_TABLE"] = _md_table(
        bands, [("amount_band", "Amount band"), ("transactions", "Transactions"),
                ("frauds", "Frauds"), ("fraud_rate_pct", "Fraud rate (%)")],
        {"transactions": ",", "frauds": ","},
    )
    # rate already in %, format manually as string
    rows = []
    for _, r in bands.iterrows():
        rows.append(f"| {r.amount_band} | {int(r.transactions):,} | {int(r.frauds)} | {r.fraud_rate_pct:.3f}% |")
    tables["BAND_TABLE"] = "\n".join([
        "| Amount band | Transactions | Frauds | Fraud rate |", "|---|---|---|---|", *rows])

    amt = pd.read_csv(TAB / "amount_stats.csv")
    amt["class"] = amt["class"].str.capitalize()
    tables["AMOUNT_TABLE"] = _md_table(
        amt, [("class", "Class"), ("n", "Transactions"), ("mean", "Mean"),
              ("median", "Median"), ("p95", "95th pct"), ("max", "Max"),
              ("total_value", "Total value"), ("share_of_total_value_pct", "Share of value")],
        {"n": ",", "mean": ",.2f", "median": ",.2f", "p95": ",.2f", "max": ",.2f",
         "total_value": ",.0f", "share_of_total_value_pct": ".3f"},
    )

    dist = pd.read_csv(TAB / "class_distribution.csv")
    dist["prevalence"] = dist["prevalence_pct"].apply(lambda v: f"{v:.4f}%")
    dist["imbalance"] = dist["imbalance_ratio"].apply(lambda v: f"1 : {v:,.1f}")
    tables["SPLIT_TABLE"] = _md_table(
        dist, [("split", "Split"), ("rows", "Rows"), ("fraud", "Frauds"),
               ("legitimate", "Legitimate"), ("prevalence", "Prevalence"),
               ("imbalance", "Imbalance")],
        {"rows": ",", "fraud": ",", "legitimate": ","},
    )

    scen = pd.read_csv(TAB / "cost_threshold_scenarios.csv")
    scen["cfp_s"] = scen["cfp"].apply(lambda v: f"${v:.0f}")
    scen["lf_s"] = scen["loss_factor"].apply(lambda v: f"{v:.1f}")
    scen["val_cost_s"] = scen["val_total_cost"].apply(lambda v: f"${v:,.0f}")
    scen["test_cost_s"] = scen["test_total_cost"].apply(lambda v: f"${v:,.0f}")
    tables["SCENARIO_TABLE"] = _md_table(
        scen,
        [("cfp_s", "C_FP"), ("lf_s", "Loss factor"), ("threshold", "Threshold"),
         ("val_recall", "Val recall"), ("val_precision", "Val precision"),
         ("val_cost_s", "Val cost"), ("test_recall", "Test recall"),
         ("test_precision", "Test precision"), ("test_fp", "Test FP"),
         ("test_cost_s", "Test cost")],
        {"threshold": ".3f", "val_recall": ".1%", "val_precision": ".1%",
         "test_recall": ".1%", "test_precision": ".1%",
         "test_fp": ","},
    )

    pol = pd.read_csv(TAB / "policy_comparison.csv")
    pol = pol.dropna(subset=["test_total_cost"]).copy()
    pol["thr_s"] = pol["threshold"].apply(lambda v: "—" if pd.isna(v) else f"{v:.3f}")
    pol["cost_s"] = pol["test_total_cost"].apply(lambda v: f"${v:,.0f}")
    pol["recall_s"] = pol["test_recall"].apply(lambda v: f"{v:.1%}")
    pol["prec_s"] = pol["test_precision"].apply(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
    pol["fp_s"] = pol["test_fp"].apply(lambda v: f"{int(v):,}")
    pol["fn_s"] = pol["test_fn"].apply(lambda v: f"{int(v):,}")
    tables["POLICY_TABLE"] = _md_table(
        pol, [("policy", "Policy"), ("thr_s", "Threshold"), ("recall_s", "Recall"),
              ("prec_s", "Precision"), ("fp_s", "False positives"),
              ("fn_s", "False negatives"), ("cost_s", "Test cost")],
    )

    topk = pd.read_csv(TAB / "topk_performance.csv")
    topk["prec_s"] = topk["precision_at_k"].apply(lambda v: f"{v:.1%}")
    topk["prec_ci"] = topk.apply(lambda r: f"{r.precision_ci_low:.1%}–{r.precision_ci_high:.1%}", axis=1)
    topk["rec_s"] = topk["recall_at_k"].apply(lambda v: f"{v:.1%}")
    topk["lift_s"] = topk["lift_vs_random"].apply(lambda v: f"{v:,.1f}×")
    topk["val_s"] = topk["fraud_value_capture_pct"].apply(lambda v: f"{v:.1f}%")
    tables["TOPK_TABLE"] = _md_table(
        topk,
        [("alert_group", "Alert group"), ("k", "Alerts reviewed"), ("frauds_caught", "Frauds caught"),
         ("prec_s", "Precision@k"), ("prec_ci", "95% CI"), ("rec_s", "Fraud captured"),
         ("lift_s", "Lift vs random"), ("val_s", "Fraud value captured")],
    )

    cap = pd.read_csv(TAB / "alerts_to_capture.csv")
    cap["target_s"] = cap["target_recall"].apply(lambda v: f"{v:.0%}")
    cap["alerts_s"] = cap["alerts_needed"].apply(lambda v: f"{v:,}")
    cap["pct_s"] = cap["alerts_pct_of_stream"].apply(lambda v: f"{v:.2f}%")
    cap["prec_s"] = cap["precision_in_alert_set"].apply(lambda v: f"{v:.1%}")
    tables["ALERTS_TABLE"] = _md_table(
        cap, [("target_s", "Recall target"), ("alerts_s", "Alerts needed"),
              ("pct_s", "Share of transaction stream"), ("prec_s", "Precision in alert set")],
    )

    cal = pd.read_csv(TAB / "calibration_metrics.csv")
    cal["brier_s"] = cal["brier"].apply(lambda v: f"{v:.5f}")
    cal["ece_s"] = cal["ece"].apply(lambda v: f"{v:.4f}")
    cal["mean_s"] = cal["mean_predicted"].apply(lambda v: f"{v:.4f}")
    cal["obs_s"] = cal["observed_rate"].apply(lambda v: f"{v:.4f}")
    tables["CAL_TABLE"] = _md_table(
        cal, [("dataset", "Dataset"), ("version", "Scores"), ("brier_s", "Brier score"),
              ("ece_s", "ECE"), ("mean_s", "Mean predicted"), ("obs_s", "Observed rate")],
    )

    day = pd.read_csv(TAB / "daywise_performance.csv")
    day["pr_s"] = day["pr_auc"].apply(lambda v: f"{v:.4f}")
    day["rec_s"] = day["recall"].apply(lambda v: f"{v:.1%}")
    day["prec_s"] = day["precision"].apply(lambda v: f"{v:.1%}")
    day["cost_s"] = day["total_cost"].apply(lambda v: f"${v:,.0f}")
    tables["DAYWISE_TABLE"] = _md_table(
        day, [("period", "Period"), ("n", "Transactions"), ("frauds", "Frauds"),
              ("pr_s", "PR-AUC"), ("rec_s", "Recall @ t*"), ("prec_s", "Precision @ t*"),
              ("cost_s", "Estimated cost")],
        {"n": ",", "frauds": ","},
    )

    tmp = pd.read_csv(TAB / "temporal_comparison.csv")
    tmp["pr_s"] = tmp["pr_auc"].apply(lambda v: f"{v:.4f}")
    tmp["roc_s"] = tmp["roc_auc"].apply(lambda v: f"{v:.4f}")
    tmp["rec_s"] = tmp["recall"].apply(lambda v: f"{v:.1%}")
    tmp["prec_s"] = tmp["precision"].apply(lambda v: f"{v:.1%}")
    tmp["cost_s"] = tmp["total_cost"].apply(lambda v: f"${v:,.0f}")
    tables["TEMPORAL_TABLE"] = _md_table(
        tmp, [("split", "Evaluation design"), ("n", "Test transactions"),
              ("frauds", "Test frauds"), ("pr_s", "PR-AUC"), ("roc_s", "ROC-AUC"),
              ("rec_s", "Recall"), ("prec_s", "Precision"), ("cost_s", "Estimated cost")],
        {"n": ",", "frauds": ","},
    )

    shap = pd.read_csv(TAB / "shap_mean_abs.csv").head(10).copy()
    shap.insert(0, "rank", range(1, len(shap) + 1))
    shap["mean_abs_s"] = shap["mean_abs_shap"].apply(lambda v: f"{v:.4f}")
    tables["SHAP_TABLE"] = _md_table(
        shap, [("rank", "#"), ("feature", "Feature"), ("mean_abs_s", "Mean absolute SHAP")])

    boot = pd.read_csv(TAB / "threshold_bootstrap_summary.csv").iloc[0]
    rows = [
        ("Optimal threshold (median)", f"{boot.threshold_median:.3f}"),
        ("Optimal threshold (5th–95th pct)", f"{boot.threshold_p05:.3f} – {boot.threshold_p95:.3f}"),
        ("Validation cost at optimum (median)",
         f"${pd.read_csv(TAB / 'threshold_bootstrap.csv')['total_cost'].median():,.0f}"),
        ("Recall at optimum (median)", f"{boot.recall_mean:.1%}"),
        ("Recall 5th–95th pct", f"{boot.recall_p05:.1%} – {boot.recall_p95:.1%}"),
    ]
    tables["BOOT_TABLE"] = "\n".join(
        ["| Quantity | Estimate |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows])

    ci = pd.read_csv(TAB / "test_metrics_ci.csv")
    ci["estimate_s"] = ci.apply(
        lambda r: f"{r.estimate:.3f}" if r.metric in ("pr_auc", "roc_auc", "precision", "recall", "f1")
        else f"{r.estimate:,.0f}", axis=1)
    ci["ci_s"] = ci.apply(
        lambda r: f"{r.ci_low:,.0f} – {r.ci_high:,.0f}"
        if r.metric in ("fp", "fn", "total_cost")
        else f"{r.ci_low:.3f} – {r.ci_high:.3f}", axis=1)
    ci["name"] = ci["metric"].map({
        "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision": "Precision",
        "recall": "Recall", "f1": "F1", "fp": "False positives", "fn": "False negatives",
        "total_cost": "Total cost ($)"}).fillna(ci["metric"])
    tables["CI_TABLE"] = _md_table(
        ci, [("name", "Metric"), ("estimate_s", "Point estimate"), ("ci_s", "95% bootstrap CI")])

    dd = pd.read_csv(TAB / "data_dictionary.csv")
    tables["DATA_DICT"] = _md_table(
        dd, [("column", "Column"), ("dtype", "Type"), ("description", "Description"),
             ("notes", "Notes")])

    sens = pd.read_csv(TAB / "threshold_cost_sensitivity.csv")
    sel = sens[(sens.loss_factor == 1.0) & (sens.cfp.isin([5.0, 15.0, 25.0, 50.0, 100.0]))]
    sel = sel.copy()
    sel["cfp_s"] = sel["cfp"].apply(lambda v: f"${v:.0f}")
    sel["thr_s"] = sel["optimal_threshold"].apply(lambda v: f"{v:.3f}")
    tables["SENS_TABLE"] = _md_table(
        sel, [("cfp_s", "C_FP"), ("thr_s", "Optimal threshold"),
              ("recall", "Recall at optimum"), ("precision", "Precision at optimum")],
        {"recall": ".1%", "precision": ".1%"},
    )

    return tables


def build_tokens() -> dict[str, str]:
    """Formatted inline values, recomputed from the result artefacts."""
    comp = pd.read_csv(TAB / "model_comparison.csv").sort_values(
        "val_pr_auc", ascending=False).reset_index(drop=True)
    pr_win = comp.iloc[0]
    win = pr_win
    best = json.loads((ROOT / "outputs/models/best_model.json").read_text())
    chosen = json.loads((TAB / "chosen_threshold.json").read_text())
    chosen_row = comp[(comp.model == best["model"]) & (comp.strategy == best["strategy"])].iloc[0]
    best_none = comp[comp.strategy == "none"].iloc[0]
    top2_gap = comp.iloc[0].val_pr_auc - comp.iloc[1].val_pr_auc
    resample_gain = pr_win.val_pr_auc - best_none.val_pr_auc
    scen = pd.read_csv(TAB / "cost_threshold_scenarios.csv")
    base = scen[scen.scenario == "cfp25_loss1p0"].iloc[0]
    pol = pd.read_csv(TAB / "policy_comparison.csv")
    topk = pd.read_csv(TAB / "topk_performance.csv")
    boot = pd.read_csv(TAB / "threshold_bootstrap_summary.csv").iloc[0]
    ci = pd.read_csv(TAB / "test_metrics_ci.csv").set_index("metric")
    cal = pd.read_csv(TAB / "calibration_metrics.csv")
    capture = pd.read_csv(TAB / "alerts_to_capture.csv")
    tmp = pd.read_csv(TAB / "temporal_comparison.csv").set_index("split")
    day = pd.read_csv(TAB / "daywise_performance.csv").set_index("period")
    eda = pd.read_csv(TAB / "eda_summary.csv").set_index("metric")["value"]

    def get_policy(prefix):
        m = pol[pol.policy.str.startswith(prefix)]
        return m.iloc[0] if len(m) else None

    default = get_policy("Default threshold")
    f1pol = get_policy("F1-optimal")
    noalert = get_policy("Do not investigate")
    random_split = tmp.loc["stratified random 60/20/20"]
    chrono = tmp.loc["chronological 60/20/20"]
    t10 = topk[topk.alert_group == "Top 10"].iloc[0]
    t50 = topk[topk.alert_group == "Top 50"].iloc[0]
    t100 = topk[topk.alert_group == "Top 100"].iloc[0]
    cal_raw = cal[(cal.dataset == "test") & (cal.version == "raw")].iloc[0]
    cal_iso = cal[(cal.dataset == "test") & (cal.version == "isotonic")].iloc[0]

    return {
        "N_ROWS": f"{int(eda['transactions_analysed']):,}",
        "N_FRAUD": f"{int(eda['fraudulent']):,}",
        "PREVALENCE": f"{eda['fraud_prevalence_pct']:.4f}",
        "IMBALANCE": f"{eda['legitimate_per_fraud']:.0f}",
        "FRAUD_VALUE_SHARE": f"{eda['fraud_share_of_value_pct']:.3f}",
        "BEST_MODEL": MODEL_LABELS[best["model"]],
        "BEST_STRATEGY": STRATEGY_LABELS[best["strategy"]],
        "PR_WINNER_MODEL": MODEL_LABELS[pr_win.model],
        "PR_WINNER_STRATEGY": STRATEGY_LABELS[pr_win.strategy],
        "PR_WINNER_VAL_PR": f"{pr_win.val_pr_auc:.4f}",
        "PR_WINNER_TEST_PR": f"{pr_win.test_pr_auc:.4f}",
        "BEST_VAL_PR": f"{best['val_pr_auc']:.4f}",
        "BEST_TEST_PR": f"{chosen_row.test_pr_auc:.4f}",
        "BEST_VAL_ROC": f"{chosen_row.val_roc_auc:.4f}",
        "BEST_TEST_ROC": f"{ci.loc['roc_auc', 'estimate']:.4f}",
        "BEST_NONE_MODEL": MODEL_LABELS[best_none["model"]],
        "BEST_NONE_STRATEGY": STRATEGY_LABELS[best_none["strategy"]],
        "BEST_NONE_PR": f"{best_none.val_pr_auc:.4f}",
        "RESAMPLE_GAIN": f"{resample_gain:+.5f}",
        "TOP2_GAP": f"{top2_gap:.5f}",
        "CFP": f"${chosen['cfp']:.0f}",
        "T_STAR": f"{chosen['threshold']:.3f}",
        "VAL_RECALL_OPT": f"{base.val_recall:.1%}",
        "VAL_PREC_OPT": f"{base.val_precision:.1%}",
        "VAL_FP_OPT": f"{int(base.val_fp):,}",
        "VAL_COST_OPT": f"${base.val_total_cost:,.0f}",
        "VAL_COST_05": f"${default.val_total_cost:,.0f}",
        "TEST_RECALL_OPT": f"{base.test_recall:.1%}",
        "TEST_PREC_OPT": f"{base.test_precision:.1%}",
        "TEST_FP_OPT": f"{int(base.test_fp):,}",
        "TEST_FN_OPT": f"{int(base.test_fn):,}",
        "TEST_COST_OPT": f"${base.test_total_cost:,.0f}",
        "TEST_ALERT_RATE_OPT": f"{base.test_alert_rate_pct:.2f}%",
        "TEST_COST_05": f"${default.test_total_cost:,.0f}",
        "TEST_RECALL_05": f"{default.test_recall:.1%}",
        "TEST_PREC_05": f"{default.test_precision:.1%}",
        "TEST_FP_05": f"{int(default.test_fp):,}",
        "TEST_COST_F1": f"${f1pol.test_total_cost:,.0f}",
        "TEST_RECALL_F1": f"{f1pol.test_recall:.1%}",
        "TEST_COST_NOALERT": f"${noalert.test_total_cost:,.0f}",
        "COST_REDUCTION": f"{100*(1-base.test_total_cost/noalert.test_total_cost):.1f}%",
        "COST_REDUCTION_05": f"{100*(1-default.test_total_cost/noalert.test_total_cost):.1f}%",
        "COST_PENALTY_05": f"{100*(base.test_total_cost/default.test_total_cost - 1):.1f}%",
        "COST_CI": f"${ci.loc['total_cost', 'ci_low']:,.0f}–${ci.loc['total_cost', 'ci_high']:,.0f}",
        "ALERTS50": f"{int(capture[capture.target_recall == 0.5].alerts_needed.iloc[0]):,}",
        "ALERTS80": f"{int(capture[capture.target_recall == 0.8].alerts_needed.iloc[0]):,}",
        "ALERTS90": f"{int(capture[capture.target_recall == 0.9].alerts_needed.iloc[0]):,}",
        "ALERTS90_PCT": f"{capture[capture.target_recall == 0.9].alerts_pct_of_stream.iloc[0]:.2f}%",
        "TOP10_FRAUDS": f"{int(t10.frauds_caught)}",
        "TOP10_PREC": f"{t10.precision_at_k:.1%}",
        "TOP10_RECALL": f"{t10.recall_at_k:.1%}",
        "TOP50_FRAUDS": f"{int(t50.frauds_caught)}",
        "TOP50_PREC": f"{t50.precision_at_k:.1%}",
        "TOP50_RECALL": f"{t50.recall_at_k:.1%}",
        "TOP100_FRAUDS": f"{int(t100.frauds_caught)}",
        "TOP100_PREC": f"{t100.precision_at_k:.1%}",
        "TOP100_RECALL": f"{t100.recall_at_k:.1%}",
        "TOP1PCT_PREC": f"{topk[topk.alert_group == 'Top 1%'].iloc[0].precision_at_k:.1%}",
        "BOOT_T_MED": f"{boot.threshold_median:.3f}",
        "BOOT_T_LOW": f"{boot.threshold_p05:.3f}",
        "BOOT_T_HIGH": f"{boot.threshold_p95:.3f}",
        "PR_CI_LOW": f"{ci.loc['pr_auc', 'ci_low']:.3f}",
        "PR_CI_HIGH": f"{ci.loc['pr_auc', 'ci_high']:.3f}",
        "RECALL_CI_LOW": f"{ci.loc['recall', 'ci_low']:.1%}",
        "RECALL_CI_HIGH": f"{ci.loc['recall', 'ci_high']:.1%}",
        "BRIER_RAW": f"{cal_raw.brier:.5f}",
        "BRIER_ISO": f"{cal_iso.brier:.5f}",
        "ECE_RAW": f"{cal_raw.ece:.4f}",
        "ECE_ISO": f"{cal_iso.ece:.4f}",
        "MEAN_PRED_RAW": f"{cal_raw.mean_predicted:.5f}",
        "OBS_RATE": f"{cal_raw.observed_rate:.5f}",
        "RANDOM_PR": f"{random_split.pr_auc:.4f}",
        "CHRONO_PR": f"{chrono.pr_auc:.4f}",
        "RANDOM_RECALL": f"{random_split.recall:.1%}",
        "CHRONO_RECALL": f"{chrono.recall:.1%}",
        "RANDOM_COST": f"${random_split.total_cost:,.0f}",
        "CHRONO_COST": f"${chrono.total_cost:,.0f}",
        "CHRONO_T": f"{chrono.valid_optimal_threshold:.3f}",
        "DAY1_PR": f"{day.loc['Day 1', 'pr_auc']:.4f}",
        "DAY2_PR": f"{day.loc['Day 2', 'pr_auc']:.4f}",
        "DAY1_FRAUDS": f"{int(day.loc['Day 1', 'frauds'])}",
        "DAY2_FRAUDS": f"{int(day.loc['Day 2', 'frauds'])}",
    }


TEMPLATE = None  # loaded in main


def main() -> None:
    if not TEMPLATE_PATH.exists():
        raise SystemExit(f"Report template not found: {TEMPLATE_PATH}")
    source = TEMPLATE_PATH.read_text(encoding="utf-8")
    tables = build_tables()
    tokens = build_tokens()
    for key, value in {**tables, **tokens}.items():
        source = source.replace(f"{{{{{key}}}}}", value)
    leftovers = [line for line in source.splitlines() if "{{" in line]
    if leftovers:
        print("WARNING: unresolved placeholders:")
        for line in leftovers[:10]:
            print("  ", line.strip()[:120])

    MD_PATH.write_text(source, encoding="utf-8")

    readme_source = source.replace("[TOC]\n\n", "", 1).replace("[TOC]\r\n\r\n", "", 1)
    readme_source = readme_source.replace("../outputs/", "outputs/")
    header = (
        "# Fraud Detection Under Class Imbalance\n\n"
        "Cost-sensitive credit-card fraud detection on the European Credit Card Fraud Detection dataset (ULB/Kaggle). "
        "This README contains the full technical report.\n\n"
    )
    README_PATH.write_text(header + readme_source, encoding="utf-8")

    print(f"Wrote {MD_PATH}")
    print(f"Wrote {README_PATH}")


if __name__ == "__main__":
    main()
