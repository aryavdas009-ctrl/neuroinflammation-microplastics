"""Core statistics for the benchmark suite: ablation delta-AUC, DeLong paired
AUC test, TOST equivalence, cluster bootstrap."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

SEED = 21


def poly_cols(X):
    return [c for c in X.columns if c.startswith("polymer_")]


def cv_oof_proba(X, y, groups, model, n_splits=5, seed=SEED):
    """Out-of-fold predicted probabilities under study-grouped CV."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y, groups):
        m = model()
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def rf(n_estimators=100, max_depth=12):
    return lambda: RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        random_state=SEED, n_jobs=-1)


def ablation_delta(X, y, groups, **rf_kw):
    """AUC(all features) - AUC(all features minus polymer identity).

    Positive values indicate polymer identity carries information beyond the
    remaining features. This is the test statistic for the positive control.
    """
    drop = poly_cols(X)
    a = roc_auc_score(y, cv_oof_proba(X, y, groups, rf(**rf_kw)))
    b = roc_auc_score(y, cv_oof_proba(X.drop(columns=drop), y, groups, rf(**rf_kw)))
    return a - b, a, b


# ---------------------------------------------------------------- DeLong
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, dtype=float)
    out[J] = T
    return out


def delong_var(y, probs):
    """Returns (aucs, covariance matrix) for a set of predictors on one sample.
    Standard fast DeLong implementation (Sun & Xu 2014)."""
    y = np.asarray(y)
    order = np.argsort(-y)          # positives first
    label = y[order]
    preds = np.asarray(probs)[:, order]
    m = int(label.sum())
    n = len(label) - m
    k = preds.shape[0]
    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r] = _midrank(preds[r, :m])
        ty[r] = _midrank(preds[r, m:])
        tz[r] = _midrank(preds[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s01 = np.cov(v01)
    s10 = np.cov(v10)
    if k == 1:
        s01 = np.array([[float(s01)]]); s10 = np.array([[float(s10)]])
    cov = s01 / m + s10 / n
    return aucs, cov


def delong_test(y, p1, p2):
    """Paired DeLong test for a difference in ROC-AUC between two predictors."""
    aucs, cov = delong_var(y, np.vstack([p1, p2]))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return aucs[0], aucs[1], 0.0, 1.0, (0.0, 0.0)
    se = np.sqrt(var)
    z = (aucs[0] - aucs[1]) / se
    p = 2 * stats.norm.sf(abs(z))
    d = aucs[0] - aucs[1]
    ci = (d - 1.96 * se, d + 1.96 * se)
    return aucs[0], aucs[1], z, p, ci


def tost_auc(y, p1, p2, margin=0.05):
    """Two one-sided tests for equivalence of two AUCs within +/- margin.
    Equivalence is concluded only if BOTH one-sided tests reject."""
    aucs, cov = delong_var(y, np.vstack([p1, p2]))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return 1.0, (0.0, 0.0), False
    se = np.sqrt(var)
    d = aucs[0] - aucs[1]
    p_lower = stats.norm.sf((d + margin) / se)      # H0: d <= -margin
    p_upper = stats.norm.cdf((d - margin) / se)     # H0: d >= +margin
    p = max(p_lower, p_upper)
    ci90 = (d - 1.645 * se, d + 1.645 * se)
    return p, ci90, (p < 0.05)


# ------------------------------------------------- cluster bootstrap (#5)
def cluster_bootstrap_auc(y, prob, groups, n_boot=1000, seed=SEED):
    """Resample STUDIES, not arms, so within-publication dependence is kept."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_study = {g: np.where(groups == g)[0] for g in uniq}
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by_study[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], prob[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float(np.std(out))


def arm_bootstrap_auc(y, prob, n_boot=1000, seed=SEED):
    """Naive arm-level resampling, for comparison with the clustered version."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], prob[idx]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float(np.std(out))


MODELS = {
    "Logistic Regression": lambda: Pipeline([("s", StandardScaler()),
                                             ("m", LogisticRegression(C=0.1, max_iter=2000, random_state=SEED))]),
    "KNN": lambda: Pipeline([("s", StandardScaler()),
                             ("m", KNeighborsClassifier(n_neighbors=39))]),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=2, random_state=SEED),
    "Random Forest": rf(200, 12),
}
