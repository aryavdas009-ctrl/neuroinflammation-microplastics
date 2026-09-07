"""
build_dataset.py
-----------------------------------------------------------------------------
Constructs the study-arm dataset used in:
  "Do Different Microplastic Polymers Cause Different Levels of
   Neuroinflammation? An Interpretable Machine-Learning Analysis of
   Literature-Derived Exposure Data"

TWO MODES
  --mode simulate  : generates a synthetic demonstration dataset (DEFAULT).
                     Use ONLY to verify the pipeline and to produce example
                     figures. Results from this mode are NOT scientific
                     findings and must never be reported as such.
  --mode real      : loads data/extracted_arms.csv, the file YOU fill in by
                     extracting study arms from the published literature
                     (see the extraction codebook in the paper, Appendix 1).

The two modes emit an identical schema, so the analysis script is unchanged.
-----------------------------------------------------------------------------
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

# ----------------------------------------------------------------------------
# Polymer physicochemical descriptor table.
# Values are literature-typical bulk-polymer properties; they are FIXED
# per polymer and are what allow the model to be asked whether "polymer
# identity" matters beyond measurable physicochemistry.
# ----------------------------------------------------------------------------
POLYMER_DESCRIPTORS = {
    #            density  monomer_logP  Tg_C  contact_angle  halogenated  additive_load
    "PS":       dict(density=1.05, monomer_logP=2.95, tg_c=100,  contact_angle=95,  halogenated=0, additive_load=0.20),
    "PE":       dict(density=0.94, monomer_logP=1.13, tg_c=-110, contact_angle=96,  halogenated=0, additive_load=0.15),
    "PP":       dict(density=0.90, monomer_logP=1.77, tg_c=-10,  contact_angle=102, halogenated=0, additive_load=0.20),
    "PVC":      dict(density=1.38, monomer_logP=1.62, tg_c=80,   contact_angle=90,  halogenated=1, additive_load=0.55),
    "PET":      dict(density=1.38, monomer_logP=1.90, tg_c=76,   contact_angle=78,  halogenated=0, additive_load=0.10),
    "PU":       dict(density=1.20, monomer_logP=1.50, tg_c=-50,  contact_angle=85,  halogenated=0, additive_load=0.35),
    "TWP":      dict(density=1.15, monomer_logP=3.20, tg_c=-60,  contact_angle=100, halogenated=0, additive_load=0.75),
    "PLA":      dict(density=1.25, monomer_logP=0.40, tg_c=60,   contact_angle=80,  halogenated=0, additive_load=0.10),
}

# Publication frequency in the neurotoxicity literature is heavily skewed
# toward polystyrene; the simulated sampler reproduces that skew on purpose.
POLYMER_PREVALENCE = {
    "PS": 0.44, "PE": 0.12, "PP": 0.08, "PVC": 0.09,
    "PET": 0.07, "PU": 0.05, "TWP": 0.09, "PLA": 0.06,
}

MODEL_SYSTEMS = ["BV2", "HMC3", "iPSC_microglia", "primary_mixed_glia", "in_vivo_mouse"]
MODEL_PREVALENCE = [0.34, 0.14, 0.09, 0.18, 0.25]

SHAPES = ["sphere", "fragment", "fiber"]
SURFACE = ["pristine", "COOH", "NH2", "weathered"]


def simulate(n=640, seed=21):
    """Generate a synthetic dataset with a KNOWN ground-truth mechanism.

    Ground truth built in (this is what the ML should recover):
      - surface charge (zeta) is the single strongest driver
      - particle size is second (smaller -> more inflammatory)
      - leachable additive load is third (drives PVC / tire-wear signal)
      - polymer IDENTITY beyond its descriptors contributes only weakly
      - untested endotoxin inflates apparent positives (methodological bias)
    """
    rng = np.random.default_rng(seed)
    polymers = list(POLYMER_PREVALENCE)
    p = np.array([POLYMER_PREVALENCE[k] for k in polymers])

    poly = rng.choice(polymers, size=n, p=p / p.sum())

    # --- experimental design variables ------------------------------------
    # size: log-uniform 50 nm - 10 um, but PS arms skew smaller (bead studies)
    log_size = rng.uniform(np.log10(50), np.log10(10000), n)
    log_size[poly == "PS"] -= rng.uniform(0.0, 0.7, (poly == "PS").sum())
    size_nm = 10 ** np.clip(log_size, np.log10(30), np.log10(10000))

    shape = rng.choice(SHAPES, n, p=[0.55, 0.35, 0.10])
    # commercial beads are spheres and are usually PS
    shape[(poly == "PS") & (rng.random(n) < 0.6)] = "sphere"
    shape[(poly == "TWP")] = "fragment"

    surface = rng.choice(SURFACE, n, p=[0.62, 0.14, 0.12, 0.12])
    surface[poly != "PS"] = rng.choice(["pristine", "weathered"],
                                       (poly != "PS").sum(), p=[0.78, 0.22])

    # zeta potential (mV) conditioned on surface chemistry
    zeta = np.where(surface == "NH2",  rng.normal(+31, 7, n),
           np.where(surface == "COOH", rng.normal(-44, 8, n),
           np.where(surface == "weathered", rng.normal(-33, 9, n),
                                       rng.normal(-21, 9, n))))

    dose = 10 ** rng.uniform(-0.7, 2.6, n)          # ug/mL or ug/g equivalent
    duration_h = rng.choice([6, 12, 24, 48, 72, 168, 336, 672], n,
                            p=[.06, .08, .34, .16, .10, .12, .08, .06])
    system = rng.choice(MODEL_SYSTEMS, n, p=MODEL_PREVALENCE)
    endotoxin_tested = rng.binomial(1, 0.28, n)     # rarely reported
    leachate_control = rng.binomial(1, 0.16, n)
    pub_year = rng.integers(2018, 2027, n)

    # --- descriptors -------------------------------------------------------
    desc = pd.DataFrame([POLYMER_DESCRIPTORS[p_] for p_ in poly]).reset_index(drop=True)

    # surface area per unit mass (cm2/mg), sphere approximation:
    # SSA = 6 / (density * diameter)
    ssa = 6.0 / (desc["density"].values * (size_nm * 1e-7))   # cm^2/g
    log_ssa = np.log10(ssa)

    # --- latent inflammatory propensity -----------------------------------
    poly_residual = {k: v for k, v in zip(
        polymers, rng.normal(0, 0.18, len(polymers)))}   # deliberately small
    resid = np.array([poly_residual[p_] for p_ in poly])

    z = (
        -0.75
        + 0.042 * zeta                                   # charge: dominant
        - 1.15 * (np.log10(size_nm) - 3.0)               # smaller -> higher
        + 0.62 * (np.log10(dose) - 1.0)                  # dose-response
        + 1.35 * desc["additive_load"].values            # leachables
        + 0.42 * desc["halogenated"].values
        + 0.014 * (desc["contact_angle"].values - 90)    # hydrophobicity
        + 0.30 * (shape != "sphere")
        + 0.34 * (surface == "weathered")
        + 0.28 * (np.log10(duration_h) - np.log10(24))
        + 0.45 * (1 - endotoxin_tested)                  # contamination bias
        - 0.22 * leachate_control
        + np.select([system == "in_vivo_mouse", system == "iPSC_microglia"],
                    [-0.35, -0.15], default=0.10)
        + resid
        + rng.normal(0, 0.55, n)
    )

    prob = 1 / (1 + np.exp(-z))
    y = rng.binomial(1, prob)

    df = pd.DataFrame({
        "arm_id": [f"ARM{i:04d}" for i in range(1, n + 1)],
        "study_id": [f"STU{rng.integers(1, 190):04d}" for _ in range(n)],
        "pub_year": pub_year,
        "polymer": poly,
        "size_nm": np.round(size_nm, 1),
        "log10_size_nm": np.round(np.log10(size_nm), 3),
        "shape": shape,
        "surface": surface,
        "zeta_mV": np.round(zeta, 1),
        "dose_ug_mL": np.round(dose, 3),
        "log10_dose": np.round(np.log10(dose), 3),
        "duration_h": duration_h,
        "log10_duration_h": np.round(np.log10(duration_h), 3),
        "model_system": system,
        "endotoxin_tested": endotoxin_tested,
        "leachate_control": leachate_control,
        "density": desc["density"].values,
        "monomer_logP": desc["monomer_logP"].values,
        "tg_c": desc["tg_c"].values,
        "contact_angle": desc["contact_angle"].values,
        "halogenated": desc["halogenated"].values,
        "additive_load": desc["additive_load"].values,
        "log10_ssa": np.round(log_ssa, 3),
        "neuroinflammation": y,
    })
    return df


def load_real(path="data/extracted_arms.csv"):
    df = pd.read_csv(path)
    desc = pd.DataFrame([POLYMER_DESCRIPTORS[p_] for p_ in df["polymer"]]).reset_index(drop=True)
    for c in desc.columns:
        df[c] = desc[c].values
    df["log10_size_nm"] = np.log10(df["size_nm"])
    df["log10_dose"] = np.log10(df["dose_ug_mL"])
    df["log10_duration_h"] = np.log10(df["duration_h"])
    df["log10_ssa"] = np.log10(6.0 / (df["density"] * df["size_nm"] * 1e-7))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="simulate", choices=["simulate", "real"])
    ap.add_argument("--n", type=int, default=640)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out", default="data/arms.csv")
    a = ap.parse_args()

    df = simulate(a.n, a.seed) if a.mode == "simulate" else load_real()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[{a.mode}] wrote {a.out}  shape={df.shape}  "
          f"positives={df.neuroinflammation.mean():.1%}")
