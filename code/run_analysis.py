"""SUPERSEDED. This script produced the results in the ORIGINAL submission and is
kept only so the correction is auditable.

It contains a SHAP family-normalisation error: family shares were divided by a
denominator that was not the total over all features, so the four shares summed to
107% instead of 100%. The corrected derivation is in main_analysis.py, which also
adds the valid ablation contrast, paired DeLong tests, equivalence testing and
study-clustered bootstrap intervals.

Do not use this file for new analyses.
"""
"""
run_analysis.py
-----------------------------------------------------------------------------
Interpretable ML pipeline for polymer-specific neuroinflammation.

Models : Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest
Rigor  : study-level grouping (no arm from one study spans train/test),
         stratified group 5-fold CV, bootstrap CIs, McNemar tests,
         threshold analysis, subgroup analysis, feature-set ablation
Explain: SHAP (TreeExplainer) global + local
Figures: written to figures/
-----------------------------------------------------------------------------
"""
import json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, confusion_matrix)
from statsmodels.stats.contingency_tables import mcnemar
import shap

warnings.filterwarnings("ignore")
SEED = 21
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
OUT = Path("results"); OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "figure.facecolor": "white", "savefig.bbox": "tight",
})
C_NEG, C_POS = "#4C72B0", "#C44E52"
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
           "#937860", "#DA8BC3", "#8C8C8C"]

# =============================================================================
# 1. LOAD + FEATURE MATRIX
# =============================================================================
df = pd.read_csv("data/arms.csv")

CAT = ["polymer", "shape", "surface", "model_system"]
NUM = ["log10_size_nm", "log10_ssa", "zeta_mV", "log10_dose", "log10_duration_h",
       "density", "monomer_logP", "tg_c", "contact_angle", "halogenated",
       "additive_load", "endotoxin_tested", "leachate_control"]

X = pd.get_dummies(df[CAT + NUM], columns=CAT, drop_first=False).astype(float)
y = df["neuroinflammation"].values
groups = df["study_id"].values
FEATURES = list(X.columns)
print(f"n arms={len(df)}  n features={X.shape[1]}  positives={y.mean():.1%}")

# grouped 80/20 hold-out split
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
tr, te = next(gss.split(X, y, groups))
Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
gtr = groups[tr]

# =============================================================================
# 2. HYPERPARAMETER OPTIMISATION (grouped CV on the training set only)
# =============================================================================
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

def cv_score(model, Xd=Xtr, yd=ytr, gd=gtr, metric="accuracy"):
    sc = []
    for a, b in cv.split(Xd, yd, gd):
        m = model
        m.fit(Xd.iloc[a], yd[a])
        p = m.predict(Xd.iloc[b])
        sc.append(accuracy_score(yd[b], p) if metric == "accuracy"
                  else f1_score(yd[b], p, zero_division=0))
    return float(np.mean(sc))

def lr(C):   return Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=C, max_iter=2000, random_state=SEED))])
def knn(k):  return Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=k))])
def dt(d):   return DecisionTreeClassifier(max_depth=d, random_state=SEED)
def rf(d, n):return RandomForestClassifier(max_depth=d, n_estimators=n, random_state=SEED, n_jobs=-1)

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
K_GRID = list(range(3, 62, 2))
D_GRID = list(range(1, 22))
RF_D   = list(range(2, 17))
RF_N   = [10, 25, 50, 75, 100, 150, 200]

lr_curve  = [cv_score(lr(c))  for c in C_GRID]
knn_curve = [cv_score(knn(k)) for k in K_GRID]
dt_curve  = [cv_score(dt(d))  for d in D_GRID]
rfd_curve = [cv_score(rf(d, 100)) for d in RF_D]
best_C, best_K, best_D = C_GRID[int(np.argmax(lr_curve))], K_GRID[int(np.argmax(knn_curve))], D_GRID[int(np.argmax(dt_curve))]
best_RFD = RF_D[int(np.argmax(rfd_curve))]
rfn_curve = [cv_score(rf(best_RFD, n)) for n in RF_N]
best_RFN = RF_N[int(np.argmax(rfn_curve))]
print("best:", dict(C=best_C, k=best_K, depth=best_D, rf_depth=best_RFD, rf_trees=best_RFN))

MODELS = {
    "Logistic Regression": lr(best_C),
    "KNN":                 knn(best_K),
    "Decision Tree":       dt(best_D),
    "Random Forest":       rf(best_RFD, best_RFN),
}

# =============================================================================
# 3. HELD-OUT EVALUATION
# =============================================================================
rows, probs, preds = [], {}, {}
for name, m in MODELS.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte); pr = m.predict_proba(Xte)[:, 1]
    preds[name], probs[name] = p, pr
    rows.append(dict(Model=name,
                     Accuracy=accuracy_score(yte, p),
                     Precision=precision_score(yte, p, zero_division=0),
                     Recall=recall_score(yte, p, zero_division=0),
                     F1=f1_score(yte, p, zero_division=0),
                     ROC_AUC=roc_auc_score(yte, pr),
                     PR_AUC=average_precision_score(yte, pr)))
held = pd.DataFrame(rows).set_index("Model")

# 5-fold stratified grouped CV over the FULL dataset (stability check)
cvrows = []
for name, m in MODELS.items():
    a_, p_, r_, f_ = [], [], [], []
    for i, j in cv.split(X, y, groups):
        m.fit(X.iloc[i], y[i]); pp = m.predict(X.iloc[j])
        a_.append(accuracy_score(y[j], pp)); p_.append(precision_score(y[j], pp, zero_division=0))
        r_.append(recall_score(y[j], pp, zero_division=0)); f_.append(f1_score(y[j], pp, zero_division=0))
    cvrows.append(dict(Model=name, Acc=np.mean(a_), Acc_sd=np.std(a_),
                       Prec=np.mean(p_), Prec_sd=np.std(p_),
                       Rec=np.mean(r_), Rec_sd=np.std(r_),
                       F1=np.mean(f_), F1_sd=np.std(f_)))
cvdf = pd.DataFrame(cvrows).set_index("Model")

# refit on train for downstream analyses
for m in MODELS.values():
    m.fit(Xtr, ytr)
RF = MODELS["Random Forest"]

# bootstrap CIs on the held-out set
def boot_ci(yt, pred, prob, n=1000):
    rng = np.random.default_rng(SEED); out = {k: [] for k in ["Accuracy","Precision","Recall","F1","ROC_AUC"]}
    for _ in range(n):
        idx = rng.integers(0, len(yt), len(yt))
        if len(np.unique(yt[idx])) < 2: continue
        out["Accuracy"].append(accuracy_score(yt[idx], pred[idx]))
        out["Precision"].append(precision_score(yt[idx], pred[idx], zero_division=0))
        out["Recall"].append(recall_score(yt[idx], pred[idx], zero_division=0))
        out["F1"].append(f1_score(yt[idx], pred[idx], zero_division=0))
        out["ROC_AUC"].append(roc_auc_score(yt[idx], prob[idx]))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}
bci = {n: boot_ci(yte, preds[n], probs[n]) for n in MODELS}

# McNemar
mc = {}
names = list(MODELS)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = preds[names[i]] == yte, preds[names[j]] == yte
        tbl = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
        r = mcnemar(tbl, exact=False, correction=True)
        mc[f"{names[i]} vs {names[j]}"] = (float(r.statistic), float(r.pvalue))

# threshold analysis (RF)
thr_rows = []
for t in [0.30, 0.40, 0.50, 0.60, 0.70]:
    pt = (probs["Random Forest"] >= t).astype(int)
    thr_rows.append(dict(Threshold=t, Accuracy=accuracy_score(yte, pt),
                         Precision=precision_score(yte, pt, zero_division=0),
                         Recall=recall_score(yte, pt, zero_division=0),
                         F1=f1_score(yte, pt, zero_division=0)))
thr = pd.DataFrame(thr_rows).set_index("Threshold")

# subgroup analysis
sub_rows = []
test_df = df.iloc[te].copy(); test_df["pred"] = preds["Random Forest"]
for col, label in [("polymer", "Polymer"), ("model_system", "Model system"),
                   ("shape", "Shape")]:
    for lv, g in test_df.groupby(col):
        if len(g) < 12: continue
        sub_rows.append(dict(Type=label, Subgroup=lv, N=len(g),
                             Accuracy=accuracy_score(g.neuroinflammation, g.pred),
                             Precision=precision_score(g.neuroinflammation, g.pred, zero_division=0),
                             Recall=recall_score(g.neuroinflammation, g.pred, zero_division=0)))
sub = pd.DataFrame(sub_rows)

# =============================================================================
# 4. FEATURE-SET ABLATION  (the core scientific question)
# =============================================================================
poly_cols = [c for c in FEATURES if c.startswith("polymer_")]
desc_cols = ["density", "monomer_logP", "tg_c", "contact_angle", "halogenated", "additive_load"]
phys_cols = ["log10_size_nm", "log10_ssa", "zeta_mV"] + \
            [c for c in FEATURES if c.startswith(("shape_", "surface_"))]
expo_cols = ["log10_dose", "log10_duration_h", "endotoxin_tested", "leachate_control"] + \
            [c for c in FEATURES if c.startswith("model_system_")]

SETS = {
    "A. Polymer identity only":            poly_cols,
    "B. Polymer descriptors only":         desc_cols,
    "C. Particle physics only":            phys_cols,
    "D. Exposure/context only":            expo_cols,
    "E. Physics + exposure (no polymer)":  phys_cols + expo_cols,
    "F. Full model":                       FEATURES,
    "G. Full minus polymer identity":      [c for c in FEATURES if c not in poly_cols],
}
abl = []
for label, cols in SETS.items():
    m = rf(best_RFD, best_RFN)
    aucs, f1s = [], []
    for i, j in cv.split(X, y, groups):
        m.fit(X.iloc[i][cols], y[i])
        pr = m.predict_proba(X.iloc[j][cols])[:, 1]
        aucs.append(roc_auc_score(y[j], pr))
        f1s.append(f1_score(y[j], (pr >= .5).astype(int), zero_division=0))
    abl.append(dict(Feature_set=label, k=len(cols), ROC_AUC=np.mean(aucs),
                    ROC_AUC_sd=np.std(aucs), F1=np.mean(f1s)))
abl = pd.DataFrame(abl).set_index("Feature_set")

# =============================================================================
# 5. SHAP
# =============================================================================
expl = shap.TreeExplainer(RF)
sv = expl.shap_values(Xte, check_additivity=False)
sv = sv[..., 1] if np.ndim(sv) == 3 else sv
mean_abs = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)

# =============================================================================
# 6. FIGURES
# =============================================================================
def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print("  ->", name)

# --- Fig 1 dataset overview -------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
vc = df.neuroinflammation.value_counts().sort_index()
ax[0].bar(["No response\n(0)", "Neuroinflammation\n(1)"], vc.values, color=[C_NEG, C_POS], width=.6)
for i, v in enumerate(vc.values): ax[0].text(i, v + 6, f"{v}\n({v/len(df):.1%})", ha="center", fontsize=8)
ax[0].set_ylabel("Study arms"); ax[0].set_title("A  Outcome balance"); ax[0].set_ylim(0, vc.max() * 1.25)

pc = df.polymer.value_counts()
ax[1].bar(pc.index, pc.values, color=PALETTE[:len(pc)])
ax[1].set_title("B  Arms per polymer"); ax[1].set_ylabel("Study arms")
ax[1].tick_params(axis="x", rotation=45)

for k, (lab, g) in enumerate(df.groupby("neuroinflammation")):
    ax[2].hist(g.log10_size_nm, bins=22, alpha=.65, label=f"outcome={lab}",
               color=[C_NEG, C_POS][k])
ax[2].set_xlabel("log$_{10}$ particle size (nm)"); ax[2].set_ylabel("Study arms")
ax[2].set_title("C  Size distribution by outcome"); ax[2].legend(frameon=False, fontsize=8)
fig.tight_layout(); save(fig, "fig1_dataset.png")

# --- Fig 2 correlation ------------------------------------------------------
cm_cols = ["log10_size_nm", "log10_ssa", "zeta_mV", "log10_dose", "log10_duration_h",
           "density", "monomer_logP", "tg_c", "contact_angle", "halogenated",
           "additive_load", "endotoxin_tested", "leachate_control", "neuroinflammation"]
corr = df[cm_cols].corr()
fig, ax = plt.subplots(figsize=(7.2, 6.2))
cmap = LinearSegmentedColormap.from_list("bwr2", [C_NEG, "#f2f2f2", C_POS])
im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(cm_cols))); ax.set_xticklabels(cm_cols, rotation=90, fontsize=7)
ax.set_yticks(range(len(cm_cols))); ax.set_yticklabels(cm_cols, fontsize=7)
for i in range(len(cm_cols)):
    for j in range(len(cm_cols)):
        if abs(corr.iloc[i, j]) > .28:
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr.iloc[i, j]) > .6 else "black")
fig.colorbar(im, shrink=.8, label="Pearson r")
ax.set_title("Feature correlation matrix")
fig.tight_layout(); save(fig, "fig2_correlation.png")

# --- Fig 3 optimisation -----------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9.5, 6))
ax[0,0].semilogx(C_GRID, lr_curve, "o-", color=PALETTE[0]); ax[0,0].axvline(best_C, ls="--", c="grey")
ax[0,0].set_xlabel("Inverse regularisation strength C"); ax[0,0].set_title(f"A  Logistic Regression (best C={best_C})")
ax[0,1].plot(K_GRID, knn_curve, "o-", color=PALETTE[1]); ax[0,1].axvline(best_K, ls="--", c="grey")
ax[0,1].set_xlabel("n_neighbors"); ax[0,1].set_title(f"B  KNN (best k={best_K})")
ax[1,0].plot(D_GRID, dt_curve, "o-", color=PALETTE[2]); ax[1,0].axvline(best_D, ls="--", c="grey")
ax[1,0].set_xlabel("max_depth"); ax[1,0].set_title(f"C  Decision Tree (best depth={best_D})")
ax[1,1].plot(RF_D, rfd_curve, "o-", color=PALETTE[3], label="depth (100 trees)")
ax[1,1].axvline(best_RFD, ls="--", c="grey"); ax[1,1].set_xlabel("max_depth")
ax2 = ax[1,1].twiny(); ax2.plot(RF_N, rfn_curve, "s--", color=PALETTE[4], label="n_estimators")
ax2.set_xlabel("n_estimators"); ax[1,1].set_title(f"D  Random Forest (depth={best_RFD}, trees={best_RFN})")
for a in ax.ravel(): a.set_ylabel("Grouped 5-fold CV accuracy")
fig.tight_layout(); save(fig, "fig3_optimization.png")

# --- Fig 4 model comparison -------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
mets = ["Accuracy", "Precision", "Recall", "F1"]
w, xpos = .2, np.arange(len(held))
for i, m in enumerate(mets):
    ax[0].bar(xpos + (i - 1.5) * w, held[m], w, label=m, color=PALETTE[i])
ax[0].set_xticks(xpos); ax[0].set_xticklabels(held.index, rotation=15, fontsize=8)
ax[0].set_ylim(0, 1.05); ax[0].set_ylabel("Score"); ax[0].legend(frameon=False, ncol=4, fontsize=8)
ax[0].set_title("A  Held-out test performance")
for i, m in enumerate(["Acc", "Prec", "Rec", "F1"]):
    ax[1].bar(xpos + (i - 1.5) * w, cvdf[m], w, yerr=cvdf[m + "_sd"], capsize=2,
              label=m, color=PALETTE[i])
ax[1].set_xticks(xpos); ax[1].set_xticklabels(cvdf.index, rotation=15, fontsize=8)
ax[1].set_ylim(0, 1.05); ax[1].legend(frameon=False, ncol=4, fontsize=8)
ax[1].set_title("B  Grouped 5-fold CV (mean $\\pm$ SD)")
fig.tight_layout(); save(fig, "fig4_model_comparison.png")

# --- Fig 5 ROC / PR ---------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.1))
for i, n in enumerate(MODELS):
    fpr, tpr, _ = roc_curve(yte, probs[n])
    ax[0].plot(fpr, tpr, color=PALETTE[i], label=f"{n} (AUC={held.loc[n,'ROC_AUC']:.3f})")
    pr_, rc_, _ = precision_recall_curve(yte, probs[n])
    ax[1].plot(rc_, pr_, color=PALETTE[i], label=f"{n} (AP={held.loc[n,'PR_AUC']:.3f})")
ax[0].plot([0,1],[0,1],"k--",lw=.8); ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[0].set_title("A  ROC"); ax[0].legend(frameon=False, fontsize=7.5, loc="lower right")
ax[1].axhline(yte.mean(), ls="--", c="k", lw=.8)
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("B  Precision–recall")
ax[1].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout(); save(fig, "fig5_roc_pr.png")

# --- Fig 6 confusion matrices ----------------------------------------------
fig, ax = plt.subplots(1, 4, figsize=(12, 3.1))
for i, n in enumerate(MODELS):
    cmx = confusion_matrix(yte, preds[n])
    ax[i].imshow(cmx, cmap="Blues")
    for r in range(2):
        for c in range(2):
            ax[i].text(c, r, cmx[r, c], ha="center", va="center", fontsize=12,
                       color="white" if cmx[r, c] > cmx.max()/2 else "black")
    ax[i].set_xticks([0,1]); ax[i].set_xticklabels(["Pred 0","Pred 1"], fontsize=8)
    ax[i].set_yticks([0,1]); ax[i].set_yticklabels(["True 0","True 1"], fontsize=8)
    ax[i].set_title(n, fontsize=9)
fig.suptitle("Confusion matrices, held-out test set", y=1.04, fontweight="bold")
fig.tight_layout(); save(fig, "fig6_confusion.png")

# --- Fig 7 SHAP beeswarm ----------------------------------------------------
plt.figure(figsize=(7.5, 6))
shap.summary_plot(sv, Xte, feature_names=FEATURES, max_display=18, show=False)
plt.title("SHAP feature attribution, Random Forest", fontweight="bold", fontsize=10)
plt.tight_layout(); plt.savefig(FIG / "fig7_shap_beeswarm.png"); plt.close(); print("  -> fig7_shap_beeswarm.png")

# --- Fig 8 SHAP grouped bar -------------------------------------------------
groups_map = {"Polymer identity": poly_cols, "Polymer descriptors": desc_cols,
              "Particle physics": phys_cols, "Exposure / context": expo_cols}
gsum = {k: mean_abs[[c for c in v if c in mean_abs.index]].sum() for k, v in groups_map.items()}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
top = mean_abs.head(15)[::-1]
ax[0].barh(top.index, top.values, color=PALETTE[0])
ax[0].set_xlabel("mean |SHAP value|"); ax[0].set_title("A  Top 15 individual features")
ax[0].tick_params(labelsize=7.5)
gs = pd.Series(gsum).sort_values()
ax[1].barh(gs.index, gs.values, color=[PALETTE[3], PALETTE[2], PALETTE[1], PALETTE[0]])
ax[1].set_xlabel("summed mean |SHAP value|"); ax[1].set_title("B  Attribution by feature family")
fig.tight_layout(); save(fig, "fig8_shap_grouped.png")

# --- Fig 9 SHAP dependence --------------------------------------------------
dep = ["zeta_mV", "log10_size_nm", "additive_load"]
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.4))
for i, f in enumerate(dep):
    k = FEATURES.index(f)
    s = ax[i].scatter(Xte[f], sv[:, k], c=Xte["log10_dose"], cmap="viridis", s=11)
    ax[i].axhline(0, c="grey", lw=.7)
    ax[i].set_xlabel(f); ax[i].set_ylabel("SHAP value")
    ax[i].set_title(f"{'ABC'[i]}  {f}")
fig.colorbar(s, ax=ax[2], label="log$_{10}$ dose")
fig.tight_layout(); save(fig, "fig9_shap_dependence.png")

# --- Fig 10 ablation --------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.6, 4))
o = abl.sort_values("ROC_AUC")
ax.barh(o.index, o.ROC_AUC, xerr=o.ROC_AUC_sd, capsize=3,
        color=["#C44E52" if "identity" in i and i.startswith("A") else
               "#55A868" if i.startswith(("E","F","G")) else "#4C72B0" for i in o.index])
ax.axvline(.5, ls="--", c="k", lw=.8)
ax.set_xlim(.45, 1.0); ax.set_xlabel("Grouped 5-fold CV ROC-AUC")
ax.set_title("Feature-set ablation: does polymer identity add\ninformation beyond measurable physicochemistry?")
for i, (v, s_, k) in enumerate(zip(o.ROC_AUC, o.ROC_AUC_sd, o.k)):
    ax.text(v + s_ + .018, i, f"{v:.3f}  (k={k})", va="center", fontsize=7.5)
fig.tight_layout(); save(fig, "fig10_ablation.png")

# --- Fig 11 threshold + subgroup -------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for i, m in enumerate(["Accuracy", "Precision", "Recall", "F1"]):
    ax[0].plot(thr.index, thr[m], "o-", color=PALETTE[i], label=m)
ax[0].set_xlabel("Classification threshold"); ax[0].set_ylabel("Score")
ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("A  Random Forest threshold analysis")
sp = sub[sub.Type == "Polymer"].sort_values("Accuracy")
ax[1].barh(sp.Subgroup, sp.Accuracy, color=PALETTE[0])
for i, (a, n) in enumerate(zip(sp.Accuracy, sp.N)):
    ax[1].text(a + .01, i, f"n={n}", va="center", fontsize=7.5)
ax[1].set_xlim(0, 1.12); ax[1].set_xlabel("Held-out accuracy")
ax[1].set_title("B  Per-polymer subgroup performance")
fig.tight_layout(); save(fig, "fig11_threshold_subgroup.png")

# --- Fig 12 local SHAP waterfalls ------------------------------------------
pos_i = int(np.where(yte == 1)[0][0]); neg_i = int(np.where(yte == 0)[0][0])
for tag, idx in [("neg", neg_i), ("pos", pos_i)]:
    plt.figure(figsize=(7, 4.6))
    e = shap.Explanation(values=sv[idx], base_values=float(np.mean(expl.expected_value)),
                         data=Xte.iloc[idx].values, feature_names=FEATURES)
    shap.plots.waterfall(e, max_display=11, show=False)
    plt.tight_layout(); plt.savefig(FIG / f"fig12_waterfall_{tag}.png"); plt.close()
print("  -> fig12_waterfall_neg.png / fig12_waterfall_pos.png")

# =============================================================================
# 7. EXPORT TABLES
# =============================================================================
held.round(4).to_csv(OUT / "table2_heldout.csv")
cvdf.round(4).to_csv(OUT / "table3_cv.csv")
abl.round(4).to_csv(OUT / "table4_ablation.csv")
thr.round(4).to_csv(OUT / "table5_threshold.csv")
sub.round(4).to_csv(OUT / "table6_subgroup.csv")
mean_abs.round(5).to_csv(OUT / "table7_shap.csv")
json.dump({"best_params": dict(C=best_C, k=best_K, dt_depth=best_D,
                               rf_depth=best_RFD, rf_trees=best_RFN),
           "bootstrap_ci": bci, "mcnemar": mc,
           "shap_family": {k: float(v) for k, v in gsum.items()},
           "n_arms": int(len(df)), "n_features": int(X.shape[1]),
           "positive_rate": float(y.mean()),
           "n_train": int(len(tr)), "n_test": int(len(te))},
          open(OUT / "summary.json", "w"), indent=2)

print("\n=== HELD-OUT ==="); print(held.round(4))
print("\n=== CV ==="); print(cvdf.round(4))
print("\n=== ABLATION ==="); print(abl.round(4))
print("\n=== SHAP family ==="); print(pd.Series(gsum).round(4))
print("\n=== McNemar ==="); [print(f"{k}: chi2={v[0]:.2f} p={v[1]:.4f}") for k, v in mc.items()]
print("\n=== Threshold ==="); print(thr.round(4))
print("\n=== Subgroup ==="); print(sub.round(3).to_string(index=False))
print("\n=== Bootstrap CI (RF) ==="); print(bci["Random Forest"])
