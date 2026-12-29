"""Graded polymer-effect benchmark suite (reviewer major issues 1, 2, 9).

For each scenario and replicate it records two ablation contrasts:
  delta_identity      = AUC(all) - AUC(all minus polymer one-hot columns)
                        <- the contrast reported in the original manuscript
  delta_polymer_info  = AUC(all) - AUC(all minus one-hots AND polymer descriptors)
                        <- the valid contrast, since the fixed descriptor vector
                           is a bijective re-encoding of polymer identity
"""
import sys, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from generator_v2 import generate, design_matrix
from suite_core import cv_oof_proba, rf, poly_cols

DESC = ['density', 'monomer_logP', 'tg_c', 'contact_angle', 'halogenated', 'additive_load']
N_REP = int(sys.argv[1]) if len(sys.argv) > 1 else 30

REALISTIC = dict(study_re_sd=0.55, study_prep_corr=0.8, mnar_missing=True)

SCENARIOS = []
for e in [0.0, 0.15, 0.30, 0.50, 0.75, 1.00]:
    SCENARIOS.append(dict(name="uniform", effect=e, polymer_mode="uniform",
                          batch_variation=0.15))
for e in [0.0, 0.50, 1.00]:
    SCENARIOS.append(dict(name="single_polymer", effect=e, polymer_mode="single",
                          batch_variation=0.15))
for e in [0.0, 0.50, 1.00]:
    SCENARIOS.append(dict(name="interaction", effect=e, polymer_mode="interaction",
                          batch_variation=0.15))
for e in [0.0, 0.50, 1.00]:
    SCENARIOS.append(dict(name="realistic", effect=e, polymer_mode="uniform",
                          batch_variation=0.15, **REALISTIC))
for e in [0.0, 0.50]:
    SCENARIOS.append(dict(name="nonlinear", effect=e, polymer_mode="uniform",
                          batch_variation=0.15, nonlinear=True))

rows = []
t0 = time.time()
total = len(SCENARIOS) * N_REP
done = 0
for sc in SCENARIOS:
    kw = {k: v for k, v in sc.items() if k not in ("name", "effect")}
    for r in range(N_REP):
        d = generate(seed=1000 + r, polymer_effect=sc["effect"], **kw)
        X = design_matrix(d)
        y = d.neuroinflammation.values
        g = d.study_id.values
        pc = poly_cols(X)
        desc_here = [c for c in DESC if c in X.columns]
        auc_full = roc_auc_score(y, cv_oof_proba(X, y, g, rf()))
        auc_noid = roc_auc_score(y, cv_oof_proba(X.drop(columns=pc), y, g, rf()))
        auc_nopoly = roc_auc_score(y, cv_oof_proba(X.drop(columns=pc + desc_here), y, g, rf()))
        rows.append(dict(scenario=sc["name"], effect=sc["effect"], rep=r,
                         auc_full=auc_full, auc_noid=auc_noid, auc_nopoly=auc_nopoly,
                         delta_identity=auc_full - auc_noid,
                         delta_polymer_info=auc_full - auc_nopoly,
                         pos_rate=y.mean(), zeta_missing=d.zeta_mV.isna().mean()))
        done += 1
        if done % 10 == 0:
            el = time.time() - t0
            print(f"{done}/{total}  {el/60:.1f} min elapsed, "
                  f"~{el/done*(total-done)/60:.1f} min left", flush=True)
            pd.DataFrame(rows).to_csv("suite_results.csv", index=False)

pd.DataFrame(rows).to_csv("suite_results.csv", index=False)
print("DONE", len(rows), f"{(time.time()-t0)/60:.1f} min", flush=True)
