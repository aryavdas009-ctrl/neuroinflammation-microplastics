import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix, \
    roc_auc_score, average_precision_score
from generator_v2 import generate, design_matrix
from suite_core import cv_oof_proba, MODELS, SEED

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "savefig.bbox": "tight"})
P = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
R = json.load(open("main_results.json"))
S = pd.read_csv("suite_results.csv")
SUM = json.load(open("suite_summary.json"))
out = []


def save(fig, n):
    fig.savefig(n); plt.close(fig); out.append(n); print("->", n)


# ---- F1 benchmark composition ----------------------------------------------
d1 = generate(seed=SEED, polymer_effect=0.0, batch_variation=0.15)
d2 = generate(seed=SEED, polymer_effect=0.0, batch_variation=0.15,
              study_re_sd=0.55, study_prep_corr=0.8, mnar_missing=True)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
vc = d1.neuroinflammation.value_counts().sort_index()
ax[0].bar(["No response", "Neuroinflammation"], vc.values, color=[P[0], P[3]], width=.6)
ax[0].set_ylabel("Exposure arms"); ax[0].set_title("A  Outcome balance (B1)")
pc = d1.polymer.value_counts()
ax[1].bar(pc.index, pc.values, color=P[0]); ax[1].tick_params(axis="x", rotation=45)
ax[1].set_title("B  Arms per polymer"); ax[1].set_ylabel("Exposure arms")
ax[2].hist(d1.additive_load[d1.polymer == "PVC"], bins=18, alpha=.7, color=P[3], label="PVC")
ax[2].hist(d1.additive_load[d1.polymer == "PE"], bins=18, alpha=.7, color=P[0], label="PE")
ax[2].set_xlabel("Additive-load index"); ax[2].set_ylabel("Arms")
ax[2].set_title("C  Within-polymer descriptor variation")
ax[2].legend(frameon=False, fontsize=8)
fig.tight_layout(); save(fig, "f1_benchmark.png")

# ---- F2/F3 model comparison + discrimination -------------------------------
for tag, d, key in [("B1", d1, "B1_measured"), ("B2", d2, "B2_realistic")]:
    X = design_matrix(d); y = d.neuroinflammation.values; g = d.study_id.values
    oof = {n: cv_oof_proba(X, y, g, f) for n, f in MODELS.items()}
    if tag == "B1":
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.1))
        for i, n in enumerate(oof):
            fpr, tpr, _ = roc_curve(y, oof[n])
            ax[0].plot(fpr, tpr, color=P[i], label=f"{n} ({roc_auc_score(y,oof[n]):.3f})")
            pr, rc, _ = precision_recall_curve(y, oof[n])
            ax[1].plot(rc, pr, color=P[i], label=f"{n} ({average_precision_score(y,oof[n]):.3f})")
        ax[0].plot([0, 1], [0, 1], "k--", lw=.8)
        ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
        ax[0].set_title("A  ROC (out-of-fold, study-grouped)")
        ax[0].legend(frameon=False, fontsize=7.5, loc="lower right")
        ax[1].axhline(y.mean(), ls="--", c="k", lw=.8)
        ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
        ax[1].set_title("B  Precision-recall")
        ax[1].legend(frameon=False, fontsize=7.5, loc="lower left")
        fig.tight_layout(); save(fig, "f2_discrimination.png")

# AUC with cluster-bootstrap CIs, both benchmarks
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for k, (key, title) in enumerate([("B1_measured", "A  B1 complete measurement"),
                                  ("B2_realistic", "B  B2 realistic study structure")]):
    perf = R[key]["performance"]; names = list(perf)
    v = [perf[n]["roc_auc"] for n in names]
    lo = [perf[n]["roc_auc"] - perf[n]["auc_ci_cluster"][0] for n in names]
    hi = [perf[n]["auc_ci_cluster"][1] - perf[n]["roc_auc"] for n in names]
    ax[k].bar(range(len(names)), v, yerr=[lo, hi], capsize=4, color=P[:len(names)])
    ax[k].set_xticks(range(len(names)))
    ax[k].set_xticklabels(names, rotation=20, fontsize=8, ha="right")
    ax[k].axhline(.5, ls="--", c="k", lw=.8); ax[k].set_ylim(.45, .85)
    ax[k].set_title(title)
ax[0].set_ylabel("ROC-AUC (study-clustered 95% CI)")
fig.tight_layout(); save(fig, "f3_model_auc.png")

# ---- F4 corrected SHAP attribution -----------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for k, key in enumerate(["B1_measured", "B2_realistic"]):
    sh = R[key]["shap"]; fams = list(sh["family_pct"])
    vals = [sh["family_pct"][f] for f in fams]
    lo = [vals[i] - sh["family_pct_ci"][f][0] for i, f in enumerate(fams)]
    hi = [sh["family_pct_ci"][f][1] - vals[i] for i, f in enumerate(fams)]
    o = np.argsort(vals)
    ax[k].barh([fams[i] for i in o], [vals[i] for i in o],
               xerr=[[lo[i] for i in o], [hi[i] for i in o]], capsize=3,
               color=[P[3] if "identity" in fams[i] else P[0] for i in o])
    ax[k].set_xlabel("Share of total mean |SHAP| (%)")
    ax[k].set_title(f"{'AB'[k]}  {key.split('_')[0]} (shares sum to {sh['pct_sum']:.0f}%)")
    ax[k].tick_params(labelsize=8)
fig.tight_layout(); save(fig, "f4_shap_families.png")

# ---- F5 ablation: the two contrasts ----------------------------------------
fig, ax = plt.subplots(figsize=(7.6, 3.6))
keys = ["B1_measured", "B2_realistic"]
x = np.arange(2); w = 0.35
ax.bar(x - w/2, [R[k]["delta_identity_only"] for k in keys], w,
       label="Drop polymer one-hots only (manuscript contrast)", color=P[3])
ax.bar(x + w/2, [R[k]["delta_all_polymer_info"] for k in keys], w,
       label="Drop one-hots AND descriptors (valid contrast)", color=P[2])
ax.axhline(0, c="k", lw=.8); ax.set_xticks(x); ax.set_xticklabels(["B1 measured", "B2 realistic"])
ax.set_ylabel("$\\Delta$ ROC-AUC when removed")
ax.set_title("Only the second contrast removes polymer information")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); save(fig, "f5_ablation_contrasts.png")

# ---- F6 power curves --------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
sc = "uniform"
lv = SUM[sc]["levels"]
eff = sorted(float(e) for e in lv)
ax[0].plot(eff, [lv[str(e)]["power_identity"] if str(e) in lv else lv[f"{e}"]["power_identity"] for e in eff],
           "o-", color=P[3], label="one-hots only (manuscript)")
ax[0].plot(eff, [lv[f"{e}"]["power_info"] for e in eff], "s-", color=P[2],
           label="one-hots + descriptors (valid)")
ax[0].axhline(0.8, ls="--", c="k", lw=.8); ax[0].axhline(0.05, ls=":", c="grey", lw=.8)
ax[0].set_xlabel("Planted polymer effect (SD of log-odds)")
ax[0].set_ylabel("Detection power"); ax[0].set_ylim(0, 1)
ax[0].set_title("A  Power to detect a real polymer effect")
ax[0].legend(frameon=False, fontsize=8)
for i, s in enumerate(["uniform", "single_polymer", "interaction", "realistic", "nonlinear"]):
    lv = SUM[s]["levels"]
    e = sorted(float(k) for k in lv)
    ax[1].plot(e, [lv[f"{k}"]["power_info"] for k in e], "o-", color=P[i], label=s)
ax[1].axhline(0.8, ls="--", c="k", lw=.8)
ax[1].set_xlabel("Planted polymer effect (SD of log-odds)")
ax[1].set_ylabel("Detection power"); ax[1].set_ylim(0, 1)
ax[1].set_title("B  Valid contrast, by scenario")
ax[1].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); save(fig, "f6_power.png")

# ---- F7 effect recovery -----------------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for i, s in enumerate(["uniform", "single_polymer", "interaction", "realistic", "nonlinear"]):
    g = S[S.scenario == s].groupby("effect").delta_polymer_info
    m, sd = g.mean(), g.std()
    ax.errorbar(m.index, m.values, yerr=sd.values, fmt="o-", color=P[i], capsize=3, label=s)
ax.axhline(0, c="k", lw=.8)
ax.set_xlabel("Planted polymer effect (SD of log-odds)")
ax.set_ylabel("Recovered $\\Delta$ ROC-AUC")
ax.set_title("Effect-size recovery (mean $\\pm$ SD over 30 replicates)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); save(fig, "f7_recovery.png")

print(json.dumps(out))
