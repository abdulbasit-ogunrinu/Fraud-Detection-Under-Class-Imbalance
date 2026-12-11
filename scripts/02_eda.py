"""Step 2 — exploratory analysis of class imbalance, amounts, time and features."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FEATURES, OUT_TAB, TARGET, V_COLS  # noqa: E402
from src.data import CLEAN_PATH  # noqa: E402
from src.plotting import PALETTE, save, set_style  # noqa: E402


def amount_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, part in (("legitimate", df[df[TARGET] == 0]), ("fraud", df[df[TARGET] == 1])):
        a = part["Amount"]
        rows.append({
            "class": label, "n": len(part), "total_value": a.sum(),
            "mean": a.mean(), "median": a.median(), "std": a.std(),
            "min": a.min(), "p25": a.quantile(.25), "p75": a.quantile(.75),
            "p95": a.quantile(.95), "max": a.max(),
            "share_of_total_value_pct": 100 * a.sum() / df["Amount"].sum(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    set_style()
    df = pd.read_csv(CLEAN_PATH)
    n, n_fraud = len(df), int(df[TARGET].sum())
    n_legit = n - n_fraud
    prev = n_fraud / n

    # ---------- summary / quality tables ----------
    summary = pd.DataFrame([
        ("transactions_analysed", n),
        ("fraudulent", n_fraud),
        ("legitimate", n_legit),
        ("fraud_prevalence_pct", round(100 * prev, 4)),
        ("legitimate_per_fraud", round(n_legit / n_fraud, 1)),
        ("accuracy_of_all_legit_predictor_pct", round(100 * n_legit / n, 4)),
        ("total_transaction_value", round(df["Amount"].sum(), 2)),
        ("fraud_transaction_value", round(df.loc[df[TARGET] == 1, "Amount"].sum(), 2)),
        ("fraud_share_of_value_pct", round(100 * df.loc[df[TARGET] == 1, "Amount"].sum()
                                            / df["Amount"].sum(), 4)),
        ("mean_amount_all", round(df["Amount"].mean(), 2)),
        ("median_amount_all", round(df["Amount"].median(), 2)),
        ("mean_amount_fraud", round(df.loc[df[TARGET] == 1, "Amount"].mean(), 2)),
        ("median_amount_fraud", round(df.loc[df[TARGET] == 1, "Amount"].median(), 2)),
        ("mean_amount_legit", round(df.loc[df[TARGET] == 0, "Amount"].mean(), 2)),
        ("median_amount_legit", round(df.loc[df[TARGET] == 0, "Amount"].median(), 2)),
        ("time_span_hours", round(df["Time"].max() / 3600, 2)),
        ("zero_amount_transactions", int((df["Amount"] == 0).sum())),
        ("zero_amount_fraud", int(((df["Amount"] == 0) & (df[TARGET] == 1)).sum())),
    ], columns=["metric", "value"])
    summary.to_csv(OUT_TAB / "eda_summary.csv", index=False)
    print(summary.to_string(index=False))

    amt = amount_table(df)
    amt.to_csv(OUT_TAB / "amount_stats.csv", index=False)

    # ---------- correlations ----------
    corr = df[FEATURES + [TARGET]].corr(numeric_only=True)[TARGET].drop(TARGET)
    corr_df = pd.DataFrame({"feature": corr.index, "corr_with_class": corr.values})
    corr_df["abs_corr"] = corr_df["corr_with_class"].abs()
    corr_df = corr_df.sort_values("abs_corr", ascending=False).reset_index(drop=True)
    corr_df.to_csv(OUT_TAB / "feature_class_correlation.csv", index=False)

    # ---------- time patterns ----------
    df = df.copy()
    df["hour_index"] = (df["Time"] // 3600).astype(int)
    df["hour_of_day"] = df["hour_index"] % 24
    hourly = (df.groupby("hour_index")
                .agg(transactions=(TARGET, "size"), frauds=(TARGET, "sum"),
                     value=("Amount", "sum"))
                .reset_index())
    hourly["fraud_rate_pct"] = 100 * hourly["frauds"] / hourly["transactions"]
    hourly.to_csv(OUT_TAB / "hourly_activity.csv", index=False)

    by_hod = (df.groupby("hour_of_day")
                .agg(transactions=(TARGET, "size"), frauds=(TARGET, "sum"))
                .reset_index())
    by_hod["fraud_rate_pct"] = 100 * by_hod["frauds"] / by_hod["transactions"]
    by_hod["share_of_transactions_pct"] = 100 * by_hod["transactions"] / len(df)
    by_hod["share_of_fraud_pct"] = 100 * by_hod["frauds"] / n_fraud
    by_hod.to_csv(OUT_TAB / "fraud_by_hour_of_day.csv", index=False)

    # ---------- figure 1: class imbalance ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    bars = ax.bar(["Legitimate", "Fraud"], [n_legit, n_fraud],
                  color=[PALETTE["legit"], PALETTE["fraud"]], width=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.set_title("Extreme class imbalance")
    for bar, v in zip(bars, [n_legit, n_fraud]):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.25,
                f"{v:,}\n({100*v/n:.3f}%)", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(1, n_legit * 4)

    ax = axes[1]
    shares = [100 * n_fraud / n, 100 * df.loc[df[TARGET] == 1, "Amount"].sum() / df["Amount"].sum()]
    bars = ax.bar(["Share of\ntransaction count", "Share of\ntransaction value"], shares,
                  color=[PALETTE["fraud"], PALETTE["accent"]], width=0.55)
    ax.set_ylabel("Fraud share (%)")
    ax.set_title("Fraud is rare by count and by value")
    for bar, v in zip(bars, shares):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                f"{v:.3f}%", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(shares) * 1.45)
    fig.suptitle("Figure 1 — Class imbalance in the cleaned dataset")
    save(fig, "fig01_class_imbalance.png")

    # ---------- figure 2: amount distributions ----------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    sns.histplot(np.log1p(df.loc[df[TARGET] == 0, "Amount"]), bins=80, stat="density",
                 color=PALETTE["legit"], label="Legitimate", alpha=.55, ax=ax)
    sns.histplot(np.log1p(df.loc[df[TARGET] == 1, "Amount"]), bins=40, stat="density",
                 color=PALETTE["fraud"], label="Fraud", alpha=.70, ax=ax)
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("Density")
    ax.set_title("Amount distribution by class")
    ax.legend()
    ax = axes[1]
    sns.boxplot(data=df, x=TARGET, y="Amount", hue=TARGET,
                palette={0: PALETTE["legit"], 1: PALETTE["fraud"]},
                showfliers=False, width=.45, legend=False, ax=ax)
    ax.set_yscale("log")
    ax.set_xticks([0, 1], ["Legitimate", "Fraud"])
    ax.set_ylabel("Amount (log scale)")
    ax.set_xlabel("")
    ax.set_title("Amount spread (outliers hidden)")
    fig.suptitle("Figure 2 — Amounts are bimodal: many tiny frauds plus a heavier upper tail")
    save(fig, "fig02_amount_distribution.png")

    # ---------- figure 3: temporal patterns ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    ax.bar(hourly["hour_index"], hourly["transactions"], color="#AFC6E9",
           width=1.0, label="Transactions")
    ax.set_xlabel("Hours since first transaction")
    ax.set_ylabel("Transactions per hour")
    ax.set_title("Volume and fraud counts over 48 hours")
    ax2 = ax.twinx()
    ax2.plot(hourly["hour_index"], hourly["frauds"], color=PALETTE["fraud"],
             marker="o", ms=3, lw=1.3, label="Fraud cases")
    ax2.set_ylabel("Fraud cases per hour", color=PALETTE["fraud"])
    ax2.tick_params(axis="y", colors=PALETTE["fraud"])
    ax2.set_ylim(bottom=0)
    ax2.grid(False)

    ax = axes[1]
    bars = ax.bar(by_hod["hour_of_day"], by_hod["fraud_rate_pct"],
                  color=PALETTE["fraud"], alpha=.85, width=.75)
    ax.set_xlabel("Hour of day (Time mod 24)")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Fraud rate by hour of day")
    ax.set_xticks(range(0, 24, 2))
    peak = by_hod.loc[by_hod["fraud_rate_pct"].idxmax()]
    ax.annotate(f"peak {peak.hour_of_day:.0f}:00\n{peak.fraud_rate_pct:.2f}%",
                xy=(peak.hour_of_day, peak.fraud_rate_pct),
                xytext=(peak.hour_of_day + 1.5, peak.fraud_rate_pct * .92),
                fontsize=8.5, color=PALETTE["fraud"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["fraud"], lw=.8))
    fig.suptitle("Figure 3 — Transaction timing: volume cycles and fraud concentration")
    save(fig, "fig03_time_patterns.png")

    # ---------- figure 4: correlation heatmap ----------
    top_feats = corr_df.head(10)["feature"].tolist()
    heat_cols = list(dict.fromkeys(top_feats + ["Amount", "Time", TARGET]))
    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    c = df[heat_cols].corr()
    mask = np.triu(np.ones_like(c, dtype=bool), k=1)
    sns.heatmap(c, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7.5},
                square=True, linewidths=.5, cbar_kws={"shrink": .75}, ax=ax)
    ax.set_title("Figure 4 — Correlations among the most class-relevant features")
    save(fig, "fig04_feature_correlation.png")

    # ---------- figure 5: top feature distributions ----------
    top6 = corr_df.head(6)["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, feat in zip(axes.ravel(), top6):
        lo, hi = df[feat].quantile([.005, .995])
        grid = df[(df[feat] >= lo) & (df[feat] <= hi)]
        sns.kdeplot(data=grid[grid[TARGET] == 0], x=feat, fill=True, alpha=.35,
                    color=PALETTE["legit"], label="Legitimate", ax=ax, clip=(lo, hi))
        sns.kdeplot(data=grid[grid[TARGET] == 1], x=feat, fill=True, alpha=.35,
                    color=PALETTE["fraud"], label="Fraud", ax=ax, clip=(lo, hi))
        r = corr_df.loc[corr_df.feature == feat, "corr_with_class"].iloc[0]
        ax.set_title(f"{feat}  (r = {r:+.3f})")
        ax.set_xlabel(feat)
        ax.set_ylabel("")
        ax.legend(fontsize=8)
    fig.suptitle("Figure 5 — Top PCA components carry the strongest univariate fraud signal")
    save(fig, "fig05_top_feature_distributions.png")

    # ---------- feature summaries ----------
    rows = []
    for feat in corr_df.head(12)["feature"]:
        for label, mask in (("legitimate", df[TARGET] == 0), ("fraud", df[TARGET] == 1)):
            s = df.loc[mask, feat]
            rows.append({"feature": feat, "class": label, "mean": s.mean(),
                         "median": s.median(), "std": s.std()})
    pd.DataFrame(rows).to_csv(OUT_TAB / "feature_summary_by_class.csv", index=False)

    # ---------- blind-spot diagnostics ----------
    blind = pd.DataFrame({
        "check": ["Fraud with Amount = 0", "Fraud below 1 EUR", "Fraud above 1000 EUR",
                  "Legitimate above 1000 EUR", "Fraud in first 24h", "Fraud in last 24h"],
        "count": [int(((df[TARGET] == 1) & (df.Amount == 0)).sum()),
                  int(((df[TARGET] == 1) & (df.Amount < 1)).sum()),
                  int(((df[TARGET] == 1) & (df.Amount > 1000)).sum()),
                  int(((df[TARGET] == 0) & (df.Amount > 1000)).sum()),
                  int(((df[TARGET] == 1) & (df.Time < 86400)).sum()),
                  int(((df[TARGET] == 1) & (df.Time >= 86400)).sum())],
    })
    blind.to_csv(OUT_TAB / "eda_diagnostics.csv", index=False)

    print("\nFraud by amount band:")
    bands = pd.cut(df["Amount"], [-0.01, 1, 10, 50, 100, 500, 1000, 1e9],
                   labels=["0–1", "1–10", "10–50", "50–100", "100–500", "500–1k", ">1k"])
    band = df.groupby(bands, observed=True).agg(transactions=(TARGET, "size"),
                                                frauds=(TARGET, "sum"))
    band["fraud_rate_pct"] = 100 * band["frauds"] / band["transactions"]
    print(band.to_string())
    band.reset_index().rename(columns={"Amount": "amount_band"}).to_csv(
        OUT_TAB / "fraud_by_amount_band.csv", index=False)


if __name__ == "__main__":
    main()
