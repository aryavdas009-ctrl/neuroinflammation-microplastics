"""Primary analyses on two benchmarks, addressing reviewer issues 3, 4, 5, 9, 11.

B1 "measured"  : complete physicochemical measurement, batch-level descriptor
                 variation so polymer identity and descriptors are no longer
                 informationally equivalent.
B2 "realistic" : B1 plus study-level random effects, within-study clustering of
                 particle preparation, and MNAR missingness in zeta potential.
"""
import json
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, \
    precision_score, recall_score, f1_score
from generator_v2 import generate, design_matrix
from suite_core import (cv_oof_proba, rf, poly_cols, MODELS, delong_test, tost_auc,
                        cluster_bootstrap_auc, arm_bootstrap_auc, SEED)

DESC = ['density', 'monomer_logP', 'tg_c', 'contact_angle', 'halogenated', 'additive_load']
BENCH = {
    "B1_measured": dict(batch_variation=0.15),
    "B2_realistic": dict(batch_variation=0.15, study_re_sd=0.55,
                         study_prep_corr=0.8, mnar_missing=True),
}
out = {}

for bname, kw in BENCH.items():
    d = generate(seed=SEED, polymer_effect=0.0, **kw)
    X = design_matrix(d)
    y = d.neuroinflammation.values
    g = d.study_id.values
    res = {"n_arms": len(d), "n_studies": int(d.study_id.nunique()),
           "n_features": int(X.shape[1]), "pos_rate": float(y.mean()),
           "zeta_missing": float(d.zeta_mV.isna().mean())}

    # ---------- model comparison, out-of-fold under grouped CV (#4, #5) ------
    oof = {name: cv_oof_proba(X, y, g, fn) for name, fn in MODELS.items()}
    perf = {}
    for name, p in oof.items():
        pred = (p >= 0.5).astype(int)
        lo_c, hi_c, sd_c = cluster_bootstrap_auc(y, p, g)
        lo_a, hi_a, sd_a = arm_bootstrap_auc(y, p)
        perf[name] = dict(
            accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
            recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
            roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
            auc_ci_cluster=[lo_c, hi_c], auc_sd_cluster=sd_c,
            auc_ci_arm=[lo_a, hi_a], auc_sd_arm=sd_a,
            ci_width_ratio=(hi_c - lo_c) / (hi_a - lo_a))
    res["performance"] = perf

    # paired DeLong + TOST equivalence, margin 0.05 AUC set in advance
    names = list(MODELS)
    pairs = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            auc1, auc2, z, p, ci = delong_test(y, oof[a], oof[b])
            pt, ci90, equiv = tost_auc(y, oof[a], oof[b], margin=0.05)
            pairs[f"{a} vs {b}"] = dict(auc1=auc1, auc2=auc2, delta=auc1 - auc2,
                                        delong_z=z, delong_p=p, delong_ci=list(ci),
                                        tost_p=pt, tost_ci90=list(ci90),
                                        equivalent_at_0p05=bool(equiv))
    res["paired_auc_tests"] = pairs

    # ---------- ablation, both contrasts (#2) -------------------------------
    pc = poly_cols(X)
    dh = [c for c in DESC if c in X.columns]
    size_grp = [c for c in ["log10_size_nm", "log10_ssa"] if c in X.columns]
    sets = {
        "full": list(X.columns),
        "minus_polymer_identity_only": [c for c in X.columns if c not in pc],
        "minus_all_polymer_information": [c for c in X.columns if c not in pc + dh],
        "minus_size_and_ssa_grouped": [c for c in X.columns if c not in size_grp],
        "minus_zeta": [c for c in X.columns if c != "zeta_mV"],
    }
    abl = {}
    for k, cols in sets.items():
        abl[k] = float(roc_auc_score(y, cv_oof_proba(X[cols], y, g, rf(200, 12))))
    res["ablation_auc"] = abl
    res["delta_identity_only"] = abl["full"] - abl["minus_polymer_identity_only"]
    res["delta_all_polymer_info"] = abl["full"] - abl["minus_all_polymer_information"]

    # ---------- corrected SHAP attribution (#3) -----------------------------
    model = rf(200, 12)()
    model.fit(X, y)
    sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    sv = sv[..., 1] if np.ndim(sv) == 3 else sv
    mean_abs = pd.Series(np.abs(sv).mean(0), index=X.columns)

    fam = {
        "Polymer identity": pc,
        "Polymer descriptors": dh,
        "Particle physics": size_grp + [c for c in ["zeta_mV", "zeta_missing"] if c in X.columns]
                            + [c for c in X.columns if c.startswith(("shape_", "surface_"))],
        "Exposure and context": [c for c in ["log10_dose", "log10_duration_h",
                                             "endotoxin_tested", "endotoxin_reported",
                                             "leachate_control"] if c in X.columns]
                                + [c for c in X.columns if c.startswith("model_system_")],
    }
    covered = set().union(*[set(v) for v in fam.values()])
    assert covered == set(X.columns), f"partition error: {set(X.columns) ^ covered}"
    total = float(mean_abs.sum())
    fam_raw = {k: float(mean_abs[v].sum()) for k, v in fam.items()}
    fam_pct = {k: 100 * v / total for k, v in fam_raw.items()}

    # cluster bootstrap CIs on family shares, resampling studies
    rng = np.random.default_rng(SEED)
    uniq = np.unique(g)
    idx_by = {s: np.where(g == s)[0] for s in uniq}
    boots = {k: [] for k in fam}
    abs_sv = np.abs(sv)
    for _ in range(500):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by[s] for s in pick])
        ma = pd.Series(abs_sv[idx].mean(0), index=X.columns)
        tt = ma.sum()
        for k, v in fam.items():
            boots[k].append(100 * ma[v].sum() / tt)
    fam_ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
              for k, v in boots.items()}

    res["shap"] = dict(total_mean_abs=total, family_raw=fam_raw,
                       family_pct=fam_pct, family_pct_ci=fam_ci,
                       pct_sum=float(sum(fam_pct.values())),
                       top15=mean_abs.sort_values(ascending=False).head(15).round(5).to_dict())

    # grouped feature importance: size+SSA removed together (#3, rec #2)
    base = abl["full"]
    res["grouped_drop_auc_loss"] = {
        "size_and_ssa_together": base - abl["minus_size_and_ssa_grouped"],
        "zeta_alone": base - abl["minus_zeta"],
    }
    out[bname] = res

json.dump(out, open("main_results.json", "w"), indent=2, default=float)
for b, r in out.items():
    print(f"\n===== {b} =====")
    print(f"n={r['n_arms']} studies={r['n_studies']} feats={r['n_features']} "
          f"pos={r['pos_rate']:.3f} zeta_missing={r['zeta_missing']:.2f}")
    print("SHAP family shares (sum %.1f%%):" % r["shap"]["pct_sum"])
    for k, v in r["shap"]["family_pct"].items():
        lo, hi = r["shap"]["family_pct_ci"][k]
        print(f"   {k:22} {v:5.1f}%  [{lo:.1f}, {hi:.1f}]")
    print(f"delta identity-only      = {r['delta_identity_only']:+.4f}")
    print(f"delta all-polymer-info   = {r['delta_all_polymer_info']:+.4f}")
    print("AUC (cluster vs arm bootstrap CI width ratio):")
    for k, v in r["performance"].items():
        print(f"   {k:20} AUC={v['roc_auc']:.4f} cluster CI=[{v['auc_ci_cluster'][0]:.3f},"
              f"{v['auc_ci_cluster'][1]:.3f}] ratio={v['ci_width_ratio']:.2f}")
