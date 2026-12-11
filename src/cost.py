"""Cost-sensitive threshold analysis, calibration and top-k alert utilities.

Cost definition (per the project brief):

    TotalCost(t) = sum_{i in FN(t)} Amount_i * loss_factor + C_FP * FP(t)

The transaction amount is used as a proxy for the loss exposure of a missed
fraud.  Zero-amount frauds therefore contribute no direct loss, and no recovery
or fixed chargeback fee is modelled; both limitations are discussed in the report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from src.modeling import metrics_at


def _cum_at(cum: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Value of a 1-based cumulative array at k positives (0 when k == 0)."""
    out = np.zeros_like(k, dtype=float)
    pos = k > 0
    out[pos] = cum[k[pos] - 1]
    return out


def exact_cost_curve(y: np.ndarray, p: np.ndarray, amount: np.ndarray,
                     cfp: float = 25.0, loss_factor: float = 1.0) -> pd.DataFrame:
    """Exact total cost for every unique score cutoff (flag if p >= cutoff)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    amount = np.asarray(amount, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    ps, ys, amts = p[order], y[order], amount[order]

    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    captured = np.cumsum(ys * amts)
    total_fraud_amount = float(amts[ys == 1].sum())
    total_frauds = int(ys.sum())

    uniq = np.unique(ps)[::-1]
    k = np.searchsorted(-ps, -uniq, side="right").astype(int)

    tp_k = _cum_at(tp, k)
    fp_k = _cum_at(fp, k)
    captured_k = _cum_at(captured, k)
    fn_k = total_frauds - tp_k
    fraud_loss = total_fraud_amount - captured_k
    alert_cost = cfp * fp_k
    total_cost = loss_factor * fraud_loss + alert_cost

    out = pd.DataFrame({
        "threshold": uniq,
        "tp": tp_k.astype(int), "fp": fp_k.astype(int), "fn": fn_k.astype(int),
        "tp_amount": captured_k, "fraud_loss": fraud_loss,
        "alert_cost": alert_cost, "total_cost": total_cost,
    })
    out["precision"] = out["tp"] / np.maximum(out["tp"] + out["fp"], 1)
    out["recall"] = out["tp"] / max(total_frauds, 1)
    out["alerts"] = out["tp"] + out["fp"]
    return out


def optimal_row(curve: pd.DataFrame) -> pd.Series:
    idx = curve["total_cost"].idxmin()
    # On a tie prefer the higher threshold (fewer alerts).
    best_cost = curve.loc[idx, "total_cost"]
    ties = curve[curve["total_cost"] <= best_cost + 1e-9]
    return ties.sort_values("threshold", ascending=False).iloc[0]


def cost_at(y: np.ndarray, p: np.ndarray, amount: np.ndarray, threshold: float,
            cfp: float = 25.0, loss_factor: float = 1.0) -> dict:
    y = np.asarray(y).astype(int)
    amount = np.asarray(amount, dtype=float)
    m = metrics_at(y, p, threshold)
    missed_amount = float(amount[(y == 1) & (p < threshold)].sum())
    fraud_loss = loss_factor * missed_amount
    alert_cost = cfp * m["fp"]
    m.update({"missed_fraud_amount": missed_amount, "fraud_loss": fraud_loss,
              "alert_cost": alert_cost, "total_cost": fraud_loss + alert_cost,
              "cost_per_1000_tx": 1000 * (fraud_loss + alert_cost) / len(y)})
    return m


def bootstrap_optimal_threshold(y: np.ndarray, p: np.ndarray, amount: np.ndarray,
                                cfp: float = 25.0, loss_factor: float = 1.0,
                                n_boot: int = 200, seed: int = 42) -> pd.DataFrame:
    """Bootstrap the validation set to quantify threshold-selection uncertainty."""
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() < 5:
            continue
        curve = exact_cost_curve(y[idx], p[idx], amount[idx], cfp, loss_factor)
        best = optimal_row(curve)
        rows.append({"boot": b, "threshold": float(best.threshold),
                     "total_cost": float(best.total_cost),
                     "recall": float(best.recall), "precision": float(best.precision),
                     "fp": int(best.fp), "fn": int(best.fn)})
    return pd.DataFrame(rows)


def calibrate_isotonic(y_valid: np.ndarray, p_valid: np.ndarray,
                       p_test: np.ndarray) -> tuple[np.ndarray, IsotonicRegression]:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
    iso.fit(p_valid, y_valid)
    return iso.predict(p_test), iso


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 12) -> pd.DataFrame:
    bins = np.linspace(0, 1, n_bins + 1)
    # Quantile bins avoid empty high-probability bins in rare-event scores.
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        rows.append({"bin_lower": edges[b], "bin_upper": edges[b + 1],
                     "n": int(m.sum()), "mean_predicted": float(p[m].mean()),
                     "observed_rate": float(y[m].mean())})
    return pd.DataFrame(rows)


def expected_calibration_error(table: pd.DataFrame) -> float:
    total = table["n"].sum()
    return float((table["n"] / total * (table["mean_predicted"]
                                        - table["observed_rate"]).abs()).sum())


def topk_table(y: np.ndarray, p: np.ndarray, amount: np.ndarray,
               ks: list[int] = (10, 50, 100),
               fracs: list[float] = (0.001, 0.01)) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    amount = np.asarray(amount, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    ys, amts = y[order], amount[order]
    total_frauds = int(ys.sum())
    total_fraud_value = float(amts[ys == 1].sum())
    n = len(y)
    rows = []
    groups = [(f"Top {k}", int(k)) for k in ks]
    groups += [(f"Top {frac*100:g}%", int(np.ceil(frac * n))) for frac in fracs]
    for label, k in groups:
        k = min(k, n)
        tp = int(ys[:k].sum())
        captured_value = float(amts[:k][ys[:k] == 1].sum())
        rows.append({
            "alert_group": label, "k": k,
            "alerts_share_of_test_pct": 100 * k / n,
            "frauds_caught": tp,
            "precision_at_k": tp / k,
            "recall_at_k": tp / max(total_frauds, 1),
            "lift_vs_random": (tp / k) / max(total_frauds / n, 1e-12),
            "fraud_value_caught": captured_value,
            "fraud_value_capture_pct": 100 * captured_value / max(total_fraud_value, 1e-12),
            "precision_ci_low": _wilson(tp, k)[0],
            "precision_ci_high": _wilson(tp, k)[1],
        })
    return pd.DataFrame(rows)


def _wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    ph = successes / n
    denom = 1 + z**2 / n
    centre = (ph + z**2 / (2 * n)) / denom
    half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def alerts_to_capture(y: np.ndarray, p: np.ndarray,
                      targets: tuple[float, ...] = (0.5, 0.8, 0.9)) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    cum = np.cumsum(ys)
    total = ys.sum()
    rows = []
    for target in targets:
        need = int(np.ceil(target * total))
        pos = np.searchsorted(cum, need)
        k = int(pos + 1) if pos < len(cum) else len(cum)
        rows.append({"target_recall": target, "frauds_needed": need,
                     "alerts_needed": k,
                     "alerts_pct_of_stream": 100 * k / len(y),
                     "precision_in_alert_set": need / k})
    return pd.DataFrame(rows)


def bootstrap_metrics(y: np.ndarray, p: np.ndarray, amount: np.ndarray,
                      threshold: float, cfp: float = 25.0,
                      loss_factor: float = 1.0, n_boot: int = 1000,
                      seed: int = 42) -> pd.DataFrame:
    """Percentile bootstrap CIs for headline test metrics and cost."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() < 2:
            continue
        c = cost_at(y[idx], p[idx], amount[idx], threshold, cfp, loss_factor)
        rows.append({
            "pr_auc": average_precision_score(y[idx], p[idx]),
            "roc_auc": roc_auc_score(y[idx], p[idx]),
            "precision": c["precision"], "recall": c["recall"],
            "f1": c["f1"], "fp": c["fp"], "fn": c["fn"],
            "total_cost": c["total_cost"],
        })
    return pd.DataFrame(rows)
