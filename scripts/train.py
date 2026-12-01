#!/usr/bin/env python3
"""Train cost models that predict how much each LLVM pass changes instruction count.

Usage: python scripts/train.py data/dataset.csv results/
Evaluation is 5-fold GroupKFold *by source file*, so functions from the same program never appear in both
train and test (otherwise near-duplicate functions would leak and inflate scores).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from features import FEATURE_NAMES

SEED, THRESH = 0, 0.05
MODELS = {
    "mean-baseline": lambda: DummyRegressor(strategy="mean"),
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "random-forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
    "grad-boosting": lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=SEED),
}


def oof_predict(make_model, X, y, groups, n_splits=5):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = make_model()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def main():
    data_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    targets = [c for c in df.columns if c.startswith("red_")]
    X, groups = df[FEATURE_NAMES].values, df["file"].values
    print(f"{len(df)} functions, {df['file'].nunique()} source files, {len(targets)} passes, {len(FEATURE_NAMES)} features")

    # ---- 1. Regression: predict the change in instruction count, per pass ----
    preds, rows = {}, []
    for t in targets:
        y = df[t].values
        for name, mk in MODELS.items():
            p = oof_predict(mk, X, y, groups)
            preds[(t, name)] = p
            rows.append({"pass": t[4:], "model": name, "MAE": mean_absolute_error(y, p), "R2": r2_score(y, p)})
    met = pd.DataFrame(rows)
    met.to_csv(out / "metrics.csv", index=False)
    piv = met.pivot(index="pass", columns="model", values="R2").reindex([t[4:] for t in targets])
    print("\nOut-of-fold R^2 per pass (higher is better; 0 = no better than predicting the average):")
    print(piv.round(2).to_string())

    # ---- 2. Classification view: "will this pass shrink the function by >= 5%?" ----
    crow = []
    for t in targets:
        y = (df[t].values >= THRESH)
        majority = max(y.mean(), 1 - y.mean())
        if 0.05 < y.mean() < 0.95:          # skip passes where the answer is almost always the same
            p = preds[(t, "random-forest")] >= THRESH
            crow.append({"pass": t[4:], "positive_rate": y.mean(), "majority_baseline_acc": majority, "model_acc": (p == y).mean()})
    cls = pd.DataFrame(crow)
    cls.to_csv(out / "classification.csv", index=False)
    print(f"\nClassification: does the pass shrink code by >= {THRESH:.0%}? (random forest vs. always guessing the majority)")
    print(cls.round(3).to_string(index=False))

    # ---- 3. Pass selection: pick the single best pass per function ----
    cand = [t for t in targets if t[4:] not in ("O1", "O3")]
    actual = df[cand].values
    results = {"oracle (best pass, hindsight)": actual.max(axis=1).mean()}
    for name in ("random-forest", "grad-boosting", "ridge"):
        pm = np.column_stack([preds[(t, name)] for t in cand])
        results[f"{name} picks argmax"] = actual[np.arange(len(df)), pm.argmax(axis=1)].mean()
    avg = actual.mean(axis=0)
    results[f"always {cand[int(avg.argmax())][4:]} (best fixed pass)"] = avg.max()
    results["random pass"] = avg.mean()
    print("\nPass selection: mean instruction-count reduction when running ONE pass per function")
    sel = pd.Series(results).sort_values(ascending=False)
    print(sel.round(4).to_string())
    sel.to_csv(out / "pass_selection.csv", header=["mean_reduction"])

    # ---- 4. Plots ----
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w, x = 0.2, np.arange(len(piv))
    for i, name in enumerate(MODELS):
        ax.bar(x + (i - 1.5) * w, piv[name].clip(lower=-0.5), w, label=name)
    ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=35, ha="right")
    ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("out-of-fold R² (clipped at -0.5)")
    ax.set_title("How well can we predict each pass's effect on instruction count?"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "r2_by_pass.png", dpi=150); plt.close(fig)

    show = [p for p in ("gvn", "early-cse", "instcombine", "rotate+licm") if f"red_{p}" in df]
    fig, axs = plt.subplots(1, len(show), figsize=(4 * len(show), 3.8))
    for ax, p in zip(np.atleast_1d(axs), show):
        y, q = df[f"red_{p}"].values, preds[(f"red_{p}", "random-forest")]
        ax.scatter(y, q, s=8, alpha=0.4); lo, hi = min(y.min(), q.min()), max(y.max(), q.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1); ax.set_title(p); ax.set_xlabel("actual reduction"); ax.set_ylabel("predicted")
    fig.tight_layout(); fig.savefig(out / "pred_vs_actual.png", dpi=150); plt.close(fig)

    imp = np.zeros(len(FEATURE_NAMES))
    for t in targets:
        rf = MODELS["random-forest"](); rf.fit(X, df[t].values); imp += rf.feature_importances_
    imp = pd.Series(imp / len(targets), index=FEATURE_NAMES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 6)); imp.plot.barh(ax=ax); ax.set_title("Mean feature importance (random forest)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=150); plt.close(fig)
    print("\nTop features:", ", ".join(imp.sort_values(ascending=False).index[:5]))
    print(f"\nSaved metrics and plots to {out}/")


if __name__ == "__main__":
    main()
