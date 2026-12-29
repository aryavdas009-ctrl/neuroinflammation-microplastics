"""
generator_v2.py
===============================================================================
Benchmark generator addressing reviewer major issues 1, 2, 9 and 11.

Changes from v1:
  #1  polymer identity carries a TUNABLE direct effect (zero / weak / moderate /
      strong), in several shapes: uniform across polymers, restricted to a
      single polymer, or expressed only through an interaction with size.
  #1  optional nonlinear / non-monotonic dose response and size x charge
      interaction, so tree models have a real chance to beat a linear model.
  #2  within-polymer variation in descriptors (batch-level additive loading and
      surface properties), so polymer identity and descriptors are no longer
      informationally equivalent.
  #9  study-level random effects, within-study correlation in particle
      preparation, systematic between-lab variation, and MNAR missingness in
      physicochemical measurements (missingness depends on polymer, model
      system and publication year, not random).
  #11 endotoxin is split into three distinct variables: the latent measured
      level, whether a test was performed, and whether it was reported. The
      OUTCOME depends on the latent level only; reporting is correlated with it
      to a tunable degree.
===============================================================================
"""
import numpy as np
import pandas as pd

POLYMER_DESCRIPTORS = {
    "PS":  dict(density=1.05, monomer_logP=2.95, tg_c=100,  contact_angle=95,  halogenated=0, additive_load=0.20),
    "PE":  dict(density=0.94, monomer_logP=1.13, tg_c=-110, contact_angle=96,  halogenated=0, additive_load=0.15),
    "PP":  dict(density=0.90, monomer_logP=1.77, tg_c=-10,  contact_angle=102, halogenated=0, additive_load=0.20),
    "PVC": dict(density=1.38, monomer_logP=1.62, tg_c=80,   contact_angle=90,  halogenated=1, additive_load=0.55),
    "PET": dict(density=1.38, monomer_logP=1.90, tg_c=76,   contact_angle=78,  halogenated=0, additive_load=0.10),
    "PU":  dict(density=1.20, monomer_logP=1.50, tg_c=-50,  contact_angle=85,  halogenated=0, additive_load=0.35),
    "TWP": dict(density=1.15, monomer_logP=3.20, tg_c=-60,  contact_angle=100, halogenated=0, additive_load=0.75),
    "PLA": dict(density=1.25, monomer_logP=0.40, tg_c=60,   contact_angle=80,  halogenated=0, additive_load=0.10),
}
POLYMERS = list(POLYMER_DESCRIPTORS)
PREVALENCE = np.array([0.44, 0.12, 0.08, 0.09, 0.07, 0.05, 0.09, 0.06])
MODEL_SYSTEMS = ["BV2", "HMC3", "iPSC_microglia", "primary_mixed_glia",
                 "primary_human_astrocytes", "in_vivo_mouse"]
MODEL_PREV = [0.32, 0.13, 0.08, 0.15, 0.08, 0.24]
SHAPES = ["sphere", "fragment", "fiber"]
SURFACE = ["pristine", "COOH", "NH2", "weathered"]

# Fixed structural coefficients (unchanged from v1 where they existed).
BETA = dict(zeta=0.042, size=-1.15, dose=0.62, additive=1.35, halogen=0.42,
            contact=0.014, nonsphere=0.30, weathered=0.34, duration=0.28,
            endotoxin=0.45, leachate=-0.22, intercept=-0.75)


def generate(
    n_arms=640,
    n_studies=184,
    seed=21,
    # --- reviewer #1: polymer positive control -------------------------------
    polymer_effect=0.0,            # SD of the direct polymer effect on log-odds
    polymer_mode="uniform",        # uniform | single | interaction
    single_polymer="PVC",          # used when polymer_mode == "single"
    # --- reviewer #1: response shape ----------------------------------------
    nonlinear=False,               # non-monotonic dose + size x charge interaction
    # --- reviewer #2: within-polymer descriptor variation --------------------
    batch_variation=0.0,           # SD of per-arm jitter on additive load / contact angle
    # --- reviewer #9: realistic study structure ------------------------------
    study_re_sd=0.0,               # SD of study-level random intercept
    study_prep_corr=0.0,           # 0-1: how strongly particle prep clusters within study
    mnar_missing=False,            # MNAR missingness in zeta
    # --- reviewer #11: endotoxin decomposition -------------------------------
    endotoxin_report_corr=0.7,     # corr between latent contamination and reporting
):
    rng = np.random.default_rng(seed)

    # ---- study structure (reviewer #9) -------------------------------------
    study_ids = rng.integers(0, n_studies, n_arms)
    study_re = rng.normal(0, study_re_sd, n_studies)[study_ids]
    # each study has a "house style" of particle preparation
    study_size_offset = rng.normal(0, 0.45, n_studies)[study_ids] * study_prep_corr
    study_zeta_offset = rng.normal(0, 9.0, n_studies)[study_ids] * study_prep_corr
    study_polymer_pref = rng.integers(0, len(POLYMERS), n_studies)

    # polymer: studies tend to reuse one polymer (real labs do)
    poly_idx = np.where(
        rng.random(n_arms) < 0.55 * study_prep_corr,
        study_polymer_pref[study_ids],
        rng.choice(len(POLYMERS), n_arms, p=PREVALENCE / PREVALENCE.sum()),
    )
    poly = np.array(POLYMERS)[poly_idx]

    # ---- particle properties ----------------------------------------------
    log_size = rng.uniform(np.log10(50), np.log10(10000), n_arms) + study_size_offset
    log_size[poly == "PS"] -= rng.uniform(0, 0.7, (poly == "PS").sum())
    size_nm = 10 ** np.clip(log_size, np.log10(30), np.log10(10000))

    shape = rng.choice(SHAPES, n_arms, p=[0.55, 0.35, 0.10])
    shape[poly == "TWP"] = "fragment"
    surface = np.where(poly == "PS",
                       rng.choice(SURFACE, n_arms, p=[0.62, 0.14, 0.12, 0.12]),
                       rng.choice(["pristine", "weathered"], n_arms, p=[0.78, 0.22]))

    zeta_true = np.where(surface == "NH2",  rng.normal(+31, 7, n_arms),
                np.where(surface == "COOH", rng.normal(-44, 8, n_arms),
                np.where(surface == "weathered", rng.normal(-33, 9, n_arms),
                                            rng.normal(-21, 9, n_arms)))) + study_zeta_offset

    dose = 10 ** rng.uniform(-0.7, 2.6, n_arms)
    duration_h = rng.choice([6, 12, 24, 48, 72, 168, 336, 672], n_arms,
                            p=[.06, .08, .34, .16, .10, .12, .08, .06])
    system = rng.choice(MODEL_SYSTEMS, n_arms, p=MODEL_PREV)
    pub_year = rng.integers(2018, 2027, n_arms)

    # ---- descriptors, with within-polymer batch variation (reviewer #2) ----
    desc = pd.DataFrame([POLYMER_DESCRIPTORS[p] for p in poly]).reset_index(drop=True)
    additive_true = desc["additive_load"].values.copy()
    contact_true = desc["contact_angle"].values.copy()
    if batch_variation > 0:
        additive_true = np.clip(
            additive_true + rng.normal(0, batch_variation, n_arms), 0.02, 0.95)
        contact_true = contact_true + rng.normal(0, batch_variation * 25, n_arms)

    ssa = 6.0 / (desc["density"].values * (size_nm * 1e-7))
    log_ssa = np.log10(ssa)

    # ---- endotoxin decomposition (reviewer #11) ----------------------------
    # latent contamination level (log EU/mL); the OUTCOME depends on this.
    endo_level = rng.normal(0, 1, n_arms)
    # a test is more likely to be performed in later years and in vitro work
    p_tested = 1 / (1 + np.exp(-(-1.4 + 0.12 * (pub_year - 2018)
                                 + 0.5 * (system != "in_vivo_mouse"))))
    endotoxin_tested = rng.binomial(1, p_tested)
    # reporting is correlated with the latent level only to the stated degree,
    # and can only happen if a test was performed
    report_latent = (endotoxin_report_corr * (-endo_level)
                     + np.sqrt(max(1 - endotoxin_report_corr ** 2, 1e-9)) * rng.normal(0, 1, n_arms))
    endotoxin_reported = endotoxin_tested * (report_latent > 0).astype(int)
    leachate_control = rng.binomial(1, 0.16, n_arms)

    # ---- polymer direct effect (reviewer #1 positive control) --------------
    if polymer_effect <= 0:
        poly_term = np.zeros(n_arms)
    elif polymer_mode == "uniform":
        eff = rng.normal(0, polymer_effect, len(POLYMERS))
        eff -= eff.mean()
        poly_term = eff[poly_idx]
    elif polymer_mode == "single":
        poly_term = polymer_effect * 2.0 * (poly == single_polymer).astype(float)
        poly_term -= poly_term.mean()
    elif polymer_mode == "interaction":
        # effect present only for small particles of the named polymer
        small = (np.log10(size_nm) < 2.6).astype(float)
        poly_term = polymer_effect * 2.2 * small * (poly == single_polymer).astype(float)
        poly_term -= poly_term.mean()
    else:
        raise ValueError(polymer_mode)

    # ---- response surface --------------------------------------------------
    z = (BETA["intercept"]
         + BETA["zeta"] * zeta_true
         + BETA["size"] * (np.log10(size_nm) - 3.0)
         + BETA["additive"] * additive_true
         + BETA["halogen"] * desc["halogenated"].values
         + BETA["contact"] * (contact_true - 90)
         + BETA["nonsphere"] * (shape != "sphere")
         + BETA["weathered"] * (surface == "weathered")
         + BETA["duration"] * (np.log10(duration_h) - np.log10(24))
         + BETA["endotoxin"] * endo_level            # latent level, not reporting
         + BETA["leachate"] * leachate_control
         + np.select([system == "in_vivo_mouse", system == "iPSC_microglia"],
                     [-0.35, -0.15], default=0.10)
         + study_re
         + poly_term)

    if nonlinear:
        # non-monotonic dose: rises then plateaus and falls (overload / toxicity)
        d = np.log10(dose)
        z += 1.5 * np.exp(-((d - 1.1) ** 2) / 0.8) - 0.35 * np.clip(d - 2.0, 0, None)
        # size x charge interaction: charge matters far more for small particles
        z += 0.030 * zeta_true * np.clip(3.0 - np.log10(size_nm), 0, 1.5)
    else:
        z += BETA["dose"] * (np.log10(dose) - 1.0)

    z += rng.normal(0, 0.55, n_arms)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))

    # ---- MNAR missingness in zeta (reviewer #9) ----------------------------
    zeta_obs = zeta_true.astype(float)
    if mnar_missing:
        # reported far more often for functionalised PS and in recent in vitro work
        p_obs = 1 / (1 + np.exp(-(-2.1
                                  + 1.6 * (surface != "pristine")
                                  + 0.9 * (poly == "PS")
                                  + 0.14 * (pub_year - 2018)
                                  - 0.8 * (system == "in_vivo_mouse"))))
        zeta_obs[rng.random(n_arms) > p_obs] = np.nan

    return pd.DataFrame({
        "arm_id": [f"ARM{i:04d}" for i in range(1, n_arms + 1)],
        "study_id": [f"STU{s:04d}" for s in study_ids],
        "pub_year": pub_year,
        "polymer": poly,
        "size_nm": size_nm,
        "log10_size_nm": np.log10(size_nm),
        "shape": shape,
        "surface": surface,
        "zeta_mV": zeta_obs,
        "dose_ug_mL": dose,
        "log10_dose": np.log10(dose),
        "duration_h": duration_h,
        "log10_duration_h": np.log10(duration_h),
        "model_system": system,
        "endotoxin_tested": endotoxin_tested,
        "endotoxin_reported": endotoxin_reported,
        "leachate_control": leachate_control,
        "density": desc["density"].values,
        "monomer_logP": desc["monomer_logP"].values,
        "tg_c": desc["tg_c"].values,
        "contact_angle": contact_true,
        "halogenated": desc["halogenated"].values,
        "additive_load": additive_true,
        "log10_ssa": log_ssa,
        "neuroinflammation": y,
    })


CAT = ["polymer", "shape", "surface", "model_system"]
NUM = ["log10_size_nm", "log10_ssa", "zeta_mV", "log10_dose", "log10_duration_h",
       "density", "monomer_logP", "tg_c", "contact_angle", "halogenated",
       "additive_load", "endotoxin_tested", "endotoxin_reported", "leachate_control"]


def design_matrix(df):
    """One-hot + numeric matrix. Missing zeta -> median plus a missingness flag,
    so MNAR missingness is representable rather than silently dropped."""
    X = pd.get_dummies(df[CAT + NUM], columns=CAT).astype(float)
    if X["zeta_mV"].isna().any():
        X["zeta_missing"] = X["zeta_mV"].isna().astype(float)
        X["zeta_mV"] = X["zeta_mV"].fillna(X["zeta_mV"].median())
    return X
