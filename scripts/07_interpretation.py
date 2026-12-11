"""Step 7 — model interpretation: native importance, permutation importance and SHAP."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FEATURES, OUT_MODEL, OUT_TAB, SEED, TARGET  # noqa: E402
from src.data import load_split  # noqa: E402
from src.plotting import save, set_style  # noqa: E402


def shap_matrix(explainer, X: np.ndarray, model_name: str, model) -> np.ndarray:
    try:
        sv = explainer.shap_values(X)
    except Exception as exc:  # pragma: no cover - version-specific fallback
        print("  TreeExplainer failed, falling back to pred_contribs:", exc)
        import xgboost as xgb
        dm = xgb.DMatrix(X, feature_names=FEATURES)
        return model.get_booster().predict(dm, pred_contribs=True)[:, :-1]
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    return np.asarray(sv)


def main() -> None:
    set_style()
    with open(OUT_MODEL / "best_model.json", encoding="utf-8") as fh:
        best = json.load(fh)
    bundle = joblib.load(OUT_MODEL / "best_model.joblib")
    model, scaler = bundle["model"], bundle["scaler"]
    model_name = bundle["model_name"]

    valid = load_split("valid")
    test = load_split("test")
    Xv = valid[FEATURES].to_numpy(dtype=np.float32)
    yv = valid[TARGET].to_numpy(dtype=np.int8)
    Xt = test[FEATURES].to_numpy(dtype=np.float32)

    if scaler is not None:
        Xv_m = scaler.transform(Xv)
        Xt_m = scaler.transform(Xt)
    else:
        Xv_m, Xt_m = Xv, Xt

    # ---------------- native importance ----------------
    if hasattr(model, "feature_importances_"):
        native = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        native = np.abs(np.ravel(model.coef_))
    else:
        native = np.zeros(len(FEATURES))
    native = native / native.sum() if native.sum() else native
    native_tab = pd.DataFrame({"feature": FEATURES, "native_importance": native}) \
        .sort_values("native_importance", ascending=False)
    native_tab.to_csv(OUT_TAB / "feature_importance_native.csv", index=False)

    # ---------------- permutation importance (validation) ----------------
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xv_m), size=min(15000, len(Xv_m)), replace=False)
    print("Computing permutation importance ...", flush=True)
    perm = permutation_importance(
        model, Xv_m[idx], yv[idx], scoring="average_precision",
        n_repeats=5, random_state=SEED, n_jobs=-1,
    )
    perm_tab = pd.DataFrame({
        "feature": FEATURES,
        "perm_mean": perm.importances_mean,
        "perm_std": perm.importances_std,
    }).sort_values("perm_mean", ascending=False)
    perm_tab.to_csv(OUT_TAB / "feature_importance_permutation.csv", index=False)

    # ---------------- figure: native vs permutation ----------------
    top_n = 14
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    nt = native_tab.head(top_n).iloc[::-1]
    axes[0].barh(nt["feature"], nt["native_importance"], color="#4C72B0")
    axes[0].set_xlabel("Relative importance")
    axes[0].set_title("(a) Model-native importance")
    pt = perm_tab.head(top_n).iloc[::-1]
    axes[1].barh(pt["feature"], pt["perm_mean"], xerr=pt["perm_std"],
                 color="#C44E52", error_kw={"lw": 0.8, "capsize": 2})
    axes[1].set_xlabel("Drop in PR-AUC when feature is shuffled")
    axes[1].set_title("(b) Permutation importance (validation)")
    fig.suptitle("Figure 16 — What drives the selected model's fraud scores")
    save(fig, "fig16_feature_importance.png")

    # ---------------- SHAP ----------------
    print("Computing SHAP values ...", flush=True)
    sample_n = min(3000, len(Xt_m))
    sample_idx = rng.choice(len(Xt_m), size=sample_n, replace=False)
    Xs = Xt_m[sample_idx]
    Xs_display = pd.DataFrame(Xt[sample_idx], columns=FEATURES)

    if hasattr(model, "tree_method") or model_name in ("random_forest", "lightgbm", "xgboost"):
        explainer = shap.TreeExplainer(model)
        sv = shap_matrix(explainer, Xs, model_name, model)
    else:
        explainer = shap.LinearExplainer(model, Xs, feature_perturbation="interventional")
        sv = explainer.shap_values(Xs)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]

    np.save(OUT_MODEL / "shap_values_sample.npy", sv.astype(np.float32))
    Xs_display.to_csv(OUT_MODEL / "shap_sample_features.csv", index=False)

    plt.figure()
    shap.summary_plot(sv, Xs_display, show=False, max_display=15, plot_size=(9.5, 6))
    fig = plt.gcf()
    fig.suptitle("Figure 17 — SHAP summary: direction and size of feature effects", y=1.02)
    save(fig, "fig17_shap_beeswarm.png")

    plt.figure()
    shap.summary_plot(sv, Xs_display, plot_type="bar", show=False,
                      max_display=15, plot_size=(9.0, 5.5))
    fig = plt.gcf()
    fig.suptitle("Figure 17b — Mean absolute SHAP value by feature", y=1.02)
    save(fig, "fig17b_shap_bar.png")

    mean_abs = pd.DataFrame({
        "feature": FEATURES, "mean_abs_shap": np.abs(sv).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)
    mean_abs.to_csv(OUT_TAB / "shap_mean_abs.csv", index=False)

    print("\nTop features (mean |SHAP|):")
    print(mean_abs.head(10).to_string(index=False))
    print("\nInterpretation complete.")


if __name__ == "__main__":
    main()
