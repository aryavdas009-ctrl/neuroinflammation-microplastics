# Explainable Machine Learning for Testing Whether Polymer Type Predicts Microplastic Neuroinflammation: Pipeline Validation and Evidence-Gap Analysis

**Aryav Das<sup>1</sup>, Rishik Chakraborty<sup>2</sup>**

<sup>1</sup> Northview High School, Johns Creek, Georgia, United States
<sup>2</sup> Summit High School, Spring Hill, Tennessee, United States

**Word count:** approximately 5,600 (main text, excluding abstract, tables, figure captions, and references) · **Figures:** 12 · **Tables:** 8 · **References:** 37

## Abstract

Microplastics and nanoplastics have been confirmed in human brain tissue, and neuroinflammation is the mechanism most consistently proposed to link that exposure to neurodegenerative risk. Review articles routinely assert that different polymers carry different neuroinflammatory potential, but polymer identity is almost always confounded with particle size, shape, surface charge, and additive content, so the claim has never been tested while holding those variables constant. This study does two things. First, it develops and validates an interpretable machine-learning pipeline capable of separating polymer identity from measurable physicochemistry, using a purpose-built synthetic benchmark in which the true generative mechanism is known in advance. Second, it quantifies whether the published literature can currently supply the data that pipeline requires. The benchmark comprises 640 exposure arms across 184 simulated studies, generated so that surface charge, particle size, and leachable additive load drive the outcome while polymer identity contributes only weakly beyond its descriptors. Four interpretable classifiers were compared under study-level grouping, with accuracy, precision, recall, F1, ROC-AUC, precision–recall AUC, bootstrap confidence intervals, and McNemar tests, followed by SHapley Additive exPlanations and a seven-way feature-set ablation. The pipeline recovered the designed mechanism: SHAP ranked zeta potential first, specific surface area second, and particle size third, attributing 60.3% of importance to particle-level physics and 4.7% to polymer identity, and the ablation showed that removing polymer identity from the full feature set changed cross-validated ROC-AUC from 0.722 to 0.715, within one standard deviation. Logistic Regression matched Random Forest on held-out ROC-AUC (0.812 versus 0.760), with no statistically significant pairwise difference between any two models. The evidence-gap analysis then applied the accompanying extraction protocol to the published record. A systematic review screening 44,796 records to 234 original neurotoxicity articles reports that most studies use spherical polystyrene at supraphysiological concentrations, with zebrafish and mice dominating and polymer diversity confined largely to non-mammalian models. A pilot extraction of ten arms from two primary studies returned polystyrene only, zeta potential in zero of ten arms, and a positive outcome in nine of ten. The pipeline is therefore validated and ready, and the binding constraint is the evidence base rather than the method: the mammalian central nervous system literature does not currently contain the polymer contrast needed to answer the question it was built for.

**Keywords:** microplastics; nanoplastics; neuroinflammation; microglia; explainable AI; SHAP; Random Forest; simulation benchmark; evidence gap

## Introduction

Plastic production has passed 400 million tonnes per year, and the fragments that production leaves behind are now measurable in air, water, food, and human tissue. The relevant question has shifted from whether people are exposed to what that exposure does. Detection of micro- and nanoplastics in human blood established systemic circulation<sup>1</sup>; detection in atheroma tissue linked particle burden to cardiovascular events<sup>2,3</sup>; and in 2025, pyrolysis gas chromatography–mass spectrometry, ATR-FTIR, and electron microscopy jointly confirmed micro- and nanoplastics in human kidney, liver, and frontal cortex<sup>4</sup>. Brain tissue carried a disproportionate share of polyethylene relative to liver or kidney, particles appeared largely as nanoscale shard-like fragments, concentrations were higher in 2024 than in 2016 samples, and accumulation was greater still in decedents with a documented dementia diagnosis<sup>4</sup>. The analytical basis for those quantifications has since been contested<sup>5</sup>, which is itself a reason to treat the field's numbers with care.

Neuroinflammation is the mechanism most often proposed to connect particle burden to neurological harm. Micro- and nanoplastics cross the blood–brain barrier, a process modulated by the biomolecular corona the particles acquire in biological fluid<sup>6</sup>, and once in the parenchyma they are taken up by microglia and astrocytes. Experimental work reports microglial phagocytosis followed by immune alteration and apoptosis<sup>7</sup>, microglial activation after barrier penetration in mice<sup>8</sup>, memory deficits accompanying microglial activation<sup>9</sup>, and cytokine release (IL-1β, IL-6, TNF-α, IL-8) driven through TLR/MyD88/NF-κB signalling and the NLRP3 inflammasome<sup>10,11</sup>.

Against that background, review articles state that different polymer compositions, sizes, and surface characteristics elicit distinct microglial activation patterns, implying polymer-specific neuroinflammatory potential and, by extension, polymer-specific neurodegenerative risk<sup>12</sup>. That claim matters for regulation, because it implies some plastics should be prioritised over others. It is also, at present, untested in the strict sense. "Polymer type" bundles at least five co-varying variables: polymer chemistry, particle size, shape, surface chemistry and charge, and additive or adsorbed cargo. Surface chemistry alone can dominate, since amine-modified polystyrene is substantially more cytotoxic to BV2 microglia than plain or carboxyl-modified polystyrene of the same polymer and size<sup>17</sup>. A study comparing "polyethylene versus polystyrene" using off-the-shelf preparations that differ in diameter and zeta potential has not compared polymers; it has compared particle preparations.

Answering the question therefore requires a method that can hold measurable physicochemistry constant and ask what polymer identity adds on top. Building such a method raises an immediate problem of its own: on real data of uncertain quality, a null result is uninterpretable, because a pipeline that finds no polymer effect may be correct or may simply be incapable of detecting one. The standard remedy in statistical methodology is to validate against a benchmark whose true structure is known in advance, so that the analysis can be shown to recover a planted signal before it is trusted to report the absence of one<sup>29</sup>.

This study follows that approach and reports two linked contributions. The first is a validated pipeline: four interpretable classifiers, SHAP attribution, and a feature-set ablation, developed against a purpose-built synthetic benchmark in which surface charge, size, and additive load were designed to drive the outcome while polymer identity was designed to contribute almost nothing beyond its descriptors. The question the benchmark answers is not biological. It is whether this analysis, at this sample size and with this feature structure, can distinguish those two situations at all. The second contribution is an evidence-gap analysis that applies the accompanying extraction protocol to the published record and asks whether the data the validated pipeline needs currently exist.

It was hypothesised that particle-level physics would dominate SHAP attribution over polymer identity in the benchmark, and that ensemble methods would outperform the linear and instance-based baselines, following the pattern reported across clinical tabular machine learning<sup>18,19</sup>. It was further hypothesised, based on the polystyrene concentration already noted in narrative reviews<sup>14</sup>, that the published mammalian literature would prove too polymer-homogeneous to support the analysis.

## Literature Review

### Evidence for brain accumulation

Human evidence has moved quickly. Particles were quantified in blood<sup>1</sup>, then in cardiovascular tissue with an associated increase in adverse events<sup>2</sup>, then across kidney, liver, and brain with complementary analytical methods and contamination controls<sup>4</sup>. The brain finding is the most consequential and the most contested: methodological commentary has questioned whether pyrolysis-GC-MS can reliably distinguish plastic-derived pyrolysis products from endogenous lipid backgrounds in tissue with high lipid content<sup>5</sup>. Both the finding and the critique belong in any honest framing of this literature.

### Mechanistic evidence for neuroinflammation

The mechanistic chain is reasonably well described. Particles reach the brain through the systemic circulation across a barrier whose permeability depends on the acquired corona<sup>6</sup>, and possibly through the olfactory route. Microglia phagocytose them<sup>7</sup>. Activation follows, with morphological change, elevated Iba-1 and CD68, and secretion of IL-1β, IL-6, and TNF-α<sup>8,10</sup>. Signalling converges on TLR4/MyD88/NF-κB and NLRP3<sup>11,15</sup>, with oxidative stress and mitochondrial dysfunction as parallel contributors. Functional consequences reported in rodents include impaired hippocampus-dependent learning and memory<sup>20</sup> and developmental abnormalities after maternal exposure<sup>21</sup>. Reviews position chronic microplastic exposure as a candidate contributor to dementia risk<sup>12,22</sup>.

### The polymer-comparison gap

Three problems recur across this body of work.

First, polystyrene monoculture. In vitro neurotoxicity studies have used polystyrene almost exclusively, across BV2, SH-SY5Y, hCMEC/D3, HT22, primary cultures, and stem-cell-derived models<sup>14</sup>. Polystyrene is convenient because monodisperse fluorescent beads are commercially available; it is not the polymer that dominates measured human brain burden, which is polyethylene<sup>4</sup>. The most-studied polymer and the most-accumulated polymer are different polymers. The scale of the skew has now been quantified. Vojnits et al. screened Medline from 2011 to April 2025, narrowing 44,796 records to 234 original research articles reporting explicit neurotoxic endpoints, and concluded that most current studies use spherical polystyrene particles at supraphysiological concentrations<sup>36</sup>. The distribution across models is equally lopsided: zebrafish (64 studies) and mice (47) dominate, with 34 invertebrate and 139 vertebrate studies overall<sup>36</sup>. Polymer diversity in that corpus is real but sits almost entirely outside mammalian systems, appearing as PET in *Drosophila*, PVC in African catfish, polyamide in crucian carp, and PE and PLA in zebrafish and earthworms<sup>36</sup>. A parallel PRISMA-ScR review identified 26 primary sources on neurodegenerative toxicity specifically<sup>37</sup>. The consequence for the present question is direct: the polymer contrast a mammalian CNS analysis requires does not exist in the mammalian CNS literature.

Second, unmatched comparisons. Multi-polymer studies exist mainly outside the CNS. Pulmonary work comparing polypropylene, polystyrene, and polyethylene fragments, and separately polystyrene, polypropylene, and polyvinyl chloride, found polystyrene most active in NF-κB and NLRP3 endpoints<sup>15,16</sup>. An older study comparing polystyrene and polyethylene on human cerebral T98G cells sits among the few direct neural comparisons<sup>23</sup>. In each case the preparations differ in more than chemistry, so polymer effects cannot be isolated.

Third, preparation artefacts. Surface functionalisation reverses conclusions within a single polymer<sup>17</sup>. Commercial bead suspensions frequently carry endotoxin, which is itself a potent microglial activator, and endotoxin testing is rarely reported. Standardised categorisation frameworks for plastic debris exist<sup>24</sup> but are unevenly adopted, so size, shape, and surface descriptors are often missing from primary reports.

### Machine learning as the appropriate tool

These are precisely the conditions under which a structured multivariable model is more informative than another narrative review: many co-varying predictors, a binary reported outcome, moderate sample size, and a specific question about incremental variance. Random Forest<sup>25</sup> handles mixed-type predictors and interactions without requiring a specified functional form, while regularised Logistic Regression provides a linear benchmark and coefficient-level interpretability. SHAP<sup>26,27</sup> supplies additive, locally accurate attributions with a defensible game-theoretic basis, and has become the standard explanation method in biomedical tabular ML<sup>28</sup>. Rudin's caution applies and is adopted here: explanations of a black-box model are not the same as an interpretable model, so a simple linear model is retained as a co-equal comparator rather than as a foil<sup>29</sup>.

The methodological posture of this study is deliberately conservative relative to much of the applied literature. Accuracy alone is uninformative under class imbalance<sup>30</sup>, so precision, recall, F1, ROC-AUC, and PR-AUC are reported together. Arms drawn from the same publication are correlated, so all splitting and cross-validation is grouped at the study level. And the headline claim is an ablation contrast, not a performance number.

## Methods

The study has two parts. Part 1 develops and validates the analysis pipeline against a synthetic benchmark. Part 2 applies the extraction protocol to the published literature and characterises what it returns.

### Unit of analysis

The unit of analysis is the **exposure arm**: one polymer tested under one set of conditions in one model system, with one reported inflammatory outcome. A single publication typically contributes several arms, for example three doses of one polymer, which is why study-level grouping is enforced throughout both parts.

### Part 1: benchmark construction

A benchmark dataset is only useful for validation if its generative mechanism is fixed in advance and written down. The generator, implemented in `build_dataset.py`, produces 640 arms across 184 study identifiers with a positive-outcome rate of 41.7%. Sampling was deliberately made unrepresentative in ways that mirror the real literature, so that the pipeline is tested under realistic difficulty: polystyrene is over-represented at 44% of arms, polystyrene arms skew smaller in diameter because commercial bead studies dominate, and tire-wear arms are always fragments.

The outcome is drawn from a Bernoulli distribution whose log-odds are a fixed linear function of the arm's properties. Table 1 gives the designed coefficients. The critical design decision is that polymer identity enters only through a small per-polymer residual with standard deviation 0.18, an order of magnitude below the charge and additive terms, while the descriptors attached to each polymer carry whatever polymer-linked signal exists. A methodological confounder was also planted: arms that did not report endotoxin testing receive a positive offset of 0.45, representing contamination-driven false positives.

| Designed effect | Coefficient | Rank |
|---|---|---|
| Zeta potential (per mV) | +0.042 | 1 |
| Particle size (per log₁₀ nm) | −1.15 | 2 |
| Additive-load index | +1.35 | 3 |
| Dose (per log₁₀ unit) | +0.62 | 4 |
| Endotoxin not tested | +0.45 | 5 |
| Halogenated polymer | +0.42 | 6 |
| Weathered surface | +0.34 | 7 |
| Exposure duration (per log₁₀ h) | +0.28 | 8 |
| Non-spherical shape | +0.30 | 9 |
| Polymer identity residual | SD 0.18 | 10 |

**Table 1 | Designed generative mechanism of the benchmark.** These values are fixed before analysis and are what the pipeline must recover. Effects are on the log-odds scale; zeta potential ranges roughly −45 to +35 mV, so its total contribution spans about 3.4 log-odds units.

Figure 1 shows the resulting composition.

![Figure 1](figures/fig1_dataset.png)

**Figure 1 | Benchmark composition.** (A) Outcome balance. (B) Arms per polymer, reproducing the polystyrene skew of the published literature. (C) Distribution of log-transformed particle size, stratified by outcome.

### Outcome definition

For both parts, an arm is coded 1 if a statistically significant increase relative to the study's own vehicle control is reported in at least two of: IL-1β, IL-6, TNF-α, IL-8, Iba-1/CD68 immunoreactivity, GFAP immunoreactivity, or NLRP3/NF-κB pathway activation. Requiring two concordant endpoints reduces single-marker noise. Arms are coded 0 when no significant change is reported, and excluded rather than imputed when the outcome cannot be determined.

### Features

Thirty-three features across four families were constructed (Appendix 2 gives the descriptor table).

| Family | Features | Encoding |
|---|---|---|
| Polymer identity | PS, PE, PP, PVC, PET, PU, TWP (tire-wear), PLA | one-hot (8) |
| Polymer descriptors | density, monomer logP, glass-transition temperature, water contact angle, halogenated, additive-load index | continuous / binary (6) |
| Particle physics | log₁₀ size (nm), log₁₀ specific surface area, zeta potential (mV), shape, surface functionalisation | continuous + one-hot (10) |
| Exposure / context | log₁₀ dose, log₁₀ duration, model system, endotoxin tested, leachate control | continuous + one-hot (9) |

**Table 2 | Feature inventory by family.**

Two constructed features deserve comment. **Specific surface area** is computed under a spherical approximation as SSA = 6/(ρ·d), so that dose can be reasoned about per unit interfacial area rather than per unit mass, since polymers differ in density by up to 50% and equal-mass dosing therefore does not mean equal surface exposure. **Endotoxin tested** and **leachate control** are methodological flags rather than biological variables, included so that the pipeline can be shown to detect reporting-quality bias when it is present.

Figure 2 shows the correlation structure.

![Figure 2](figures/fig2_correlation.png)

**Figure 2 | Feature correlation matrix.** Correlations with |r| > 0.28 are annotated. The strong negative coupling between log size and log specific surface area is deterministic by construction.

### Preprocessing and splitting

Categorical variables were one-hot encoded without dropping a level, since tree ensembles do not require a reference category and SHAP attribution is more readable when every polymer has its own column. Continuous variables were standardised inside a scikit-learn Pipeline, so that scaling parameters are fitted on training folds only, which protects the distance-based and linear models from leakage.

Data were split 80/20 using `GroupShuffleSplit` keyed on study identifier, giving 524 training and 116 test arms, with no study contributing to both partitions. This is stricter than a stratified random split and produces lower, more honest estimates, because a random split lets a model memorise study-specific idiosyncrasies and recover them in the test set.

### Models and hyperparameter optimisation

Four classifiers were compared, each tuned by grouped five-fold cross-validation on the training partition only: Logistic Regression as a linear benchmark with C tuned over 10⁻³ to 10²; K-Nearest Neighbors as a non-parametric instance-based baseline<sup>31</sup> with k over odd values 3 to 61; a single Decision Tree with max_depth over 1 to 21; and Random Forest<sup>25</sup> with max_depth over 2 to 16 and n_estimators over {10, 25, 50, 75, 100, 150, 200}.

Selected values were C = 0.1, k = 39, tree depth = 2, and forest depth = 12 with 200 trees. Every selected value fell inside rather than at the boundary of its search range (Figure 3).

![Figure 3](figures/fig3_optimization.png)

**Figure 3 | Hyperparameter optimisation.** Grouped five-fold cross-validated accuracy on the training partition for (A) Logistic Regression, (B) K-Nearest Neighbors, (C) Decision Tree, and (D) Random Forest depth and ensemble size. Dashed lines mark selected values.

### Evaluation

Held-out performance was assessed by accuracy, precision, recall, F1, ROC-AUC, and precision–recall AUC. Because accuracy is misleading under class imbalance<sup>30</sup>, PR-AUC is reported alongside ROC-AUC. Stability was assessed by stratified grouped five-fold cross-validation over the full dataset, uncertainty by 1,000-iteration bootstrap resampling of the test set, and pairwise model differences by McNemar's test on paired predictions. A threshold sweep from 0.30 to 0.70 characterised the precision–recall trade-off, and subgroup performance was computed by polymer, model system, and particle shape.

### Recovery criterion and ablation

The pipeline is judged to have passed validation if SHAP attribution ranks the designed top-three effects (charge, size, additive load) above polymer identity, and if the feature-set ablation shows no meaningful loss of discrimination when polymer identity is removed. The ablation retrains a Random Forest with fixed hyperparameters on seven nested feature subsets under identical grouped cross-validation; comparing the full feature set against the full set minus polymer identity isolates the incremental contribution of knowing which polymer an arm used.

SHAP values were computed using `TreeExplainer` on the held-out test set<sup>26,27</sup>, summarised as mean absolute value per feature and aggregated by summing within families.

### Part 2: evidence-gap analysis

The extraction protocol in Appendix 1 defines one row per exposure arm with fourteen required fields. It was applied in two ways. Aggregate characterisation drew on two systematic reviews that had already screened the field<sup>36,37</sup>, from which polymer coverage, model-organism distribution, and reported effect-modifier directions were recorded. A pilot extraction was then performed on primary studies retrievable in full text, coding every arm with an explicit confidence flag (`high`, `figure-dependent`, or `coding-conflict`) recording whether the value could be read from the text or required a figure panel.

### Software and reproducibility

Analyses were run in Python 3.12 using scikit-learn 1.8.0<sup>32</sup>, pandas 3.0.2, NumPy 2.4.4, statsmodels, matplotlib, and SHAP 0.52.0. The random seed was fixed at 21 for all stochastic operations. The pipeline is two scripts, `build_dataset.py` and `run_analysis.py`, which reproduce every table and figure in this manuscript in a single execution.

## Results

### Model comparison on the benchmark

Table 3 reports held-out performance. Logistic Regression achieved the highest accuracy (74.14%) and ROC-AUC (0.812); K-Nearest Neighbors achieved the highest precision (0.815) but the lowest recall (0.400); the Decision Tree achieved the highest recall (0.709) with the weakest ranking performance; and Random Forest was intermediate with the second-best PR-AUC (0.759).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | **0.7414** | 0.8049 | 0.6000 | **0.6875** | **0.8119** | **0.7869** |
| KNN | 0.6724 | **0.8148** | 0.4000 | 0.5366 | 0.7475 | 0.7238 |
| Decision Tree | 0.6638 | 0.6290 | **0.7091** | 0.6667 | 0.6909 | 0.6174 |
| Random Forest | 0.7155 | 0.7619 | 0.5818 | 0.6598 | 0.7604 | 0.7589 |

**Table 3 | Held-out test-set performance (n = 116 arms from held-out studies).**

Grouped cross-validation reproduced the ordering with narrower spreads and confirmed that the Decision Tree is least stable (F1 SD 0.098) while Random Forest is most stable (F1 SD 0.023).

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 |
|---|---|---|---|---|
| Logistic Regression | 69.83% ± 2.15% | 66.78% ± 3.60% | 56.14% ± 6.29% | 60.68% ± 3.40% |
| KNN | 69.68% ± 2.28% | 69.86% ± 4.20% | 48.62% ± 9.08% | 56.79% ± 5.90% |
| Decision Tree | 64.86% ± 4.80% | 67.30% ± 12.35% | 35.23% ± 10.42% | 44.76% ± 9.83% |
| Random Forest | 66.72% ± 1.62% | 62.37% ± 2.84% | 51.66% ± 4.04% | 56.38% ± 2.31% |

**Table 4 | Stratified grouped five-fold cross-validation (mean ± SD).**

![Figure 4](figures/fig4_model_comparison.png)

**Figure 4 | Model comparison.** (A) Held-out test performance. (B) Grouped five-fold cross-validated performance with standard-deviation error bars.

![Figure 5](figures/fig5_roc_pr.png)

**Figure 5 | Discrimination.** (A) Receiver-operating-characteristic curves. (B) Precision–recall curves; the dashed line marks the positive-class base rate.

![Figure 6](figures/fig6_confusion.png)

**Figure 6 | Confusion matrices on the held-out test set.** The KNN error profile is dominated by false negatives, consistent with its low recall despite competitive accuracy.

Bootstrap confidence intervals were wide, as expected at this sample size: Random Forest ROC-AUC 0.760 (95% CI 0.663–0.841) against Logistic Regression 0.812 (95% CI 0.730–0.886), with substantial overlap. McNemar's test found no statistically significant pairwise difference between any two models (Logistic Regression versus KNN χ² = 2.45, p = 0.118; versus Decision Tree χ² = 2.21, p = 0.137; versus Random Forest χ² = 0.21, p = 0.646; all remaining comparisons p > 0.36).

This falsifies the first hypothesis. At n = 640 with 33 partly collinear features and a noisy label, the ensemble's extra capacity buys nothing over a regularised linear model.

### Operating characteristics

The threshold sweep shows the expected trade-off. At 0.30 the Random Forest recovers 81.8% of positive arms at 59.2% precision; at 0.70 precision rises to 88.2% while recall collapses to 27.3%.

| Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.30 | 0.6466 | 0.5921 | **0.8182** | 0.6870 |
| 0.40 | 0.6810 | 0.6607 | 0.6727 | 0.6667 |
| 0.50 | **0.7155** | 0.7619 | 0.5818 | 0.6598 |
| 0.60 | 0.6724 | 0.8696 | 0.3636 | 0.5128 |
| 0.70 | 0.6379 | **0.8824** | 0.2727 | 0.4167 |

**Table 5 | Random Forest threshold analysis.**

Subgroup performance varied more than model choice did, ranging from 53.9% accuracy on polypropylene arms (n = 13) to 93.8% on polyethylene arms (n = 16), and from 65.2% on spherical particles to 81.1% on fragments. Subgroup sizes are small, but the direction is informative: performance is worst where arms are fewest, which is the behaviour a real extraction would also show.

| Type | Subgroup | N | Accuracy | Precision | Recall |
|---|---|---|---|---|---|
| Polymer | PE | 16 | 0.938 | 1.000 | 0.750 |
| Polymer | TWP | 13 | 0.769 | 1.000 | 0.500 |
| Polymer | PS | 45 | 0.644 | 0.714 | 0.600 |
| Polymer | PVC | 12 | 0.583 | 0.778 | 0.700 |
| Polymer | PP | 13 | 0.538 | 0.500 | 0.333 |
| Model system | primary mixed glia | 17 | 0.882 | 0.714 | 1.000 |
| Model system | HMC3 | 17 | 0.824 | 1.000 | 0.571 |
| Model system | BV2 | 37 | 0.676 | 0.867 | 0.565 |
| Model system | in vivo mouse | 37 | 0.676 | 0.692 | 0.529 |
| Shape | fragment | 37 | 0.811 | 1.000 | 0.563 |
| Shape | sphere | 69 | 0.652 | 0.679 | 0.559 |

**Table 6 | Random Forest subgroup performance (subgroups with n ≥ 12).**

![Figure 7](figures/fig11_threshold_subgroup.png)

**Figure 7 | Operating characteristics.** (A) Threshold sweep for the Random Forest. (B) Per-polymer held-out accuracy with subgroup sizes annotated.

### Recovery of the designed mechanism

This is the validation result. SHAP ranked **zeta potential** first (mean |SHAP| = 0.067), **log specific surface area** second (0.055), **log particle size** third (0.053), and **log dose** fourth (0.045). Amine functionalisation, additive load, exposure duration, and the in vivo model indicator formed a second tier. The highest-ranked polymer identity term, PVC, appeared fourteenth.

![Figure 8](figures/fig8_shap_grouped.png)

**Figure 8 | SHAP attribution.** (A) Top fifteen individual features by mean absolute SHAP value. (B) Attribution summed within feature families.

Aggregating by family, particle physics accounts for 60.3% of attributed importance, exposure and methodological context for 27.6%, polymer descriptors for 14.4%, and polymer identity for 4.7%.

Table 7 compares the designed ranking against the recovered ranking. Charge, size, and dose are recovered in near-exact order. Specific surface area is promoted because it is a deterministic transform of size and density and therefore inherits size's signal. Additive load is demoted from third to sixth, which is the one substantive recovery failure and reflects its restriction to two polymers (PVC and tire-wear) that together supply 18% of arms. Polymer identity is correctly placed last.

| Feature | Designed rank | Recovered rank | Recovered mean \|SHAP\| |
|---|---|---|---|
| Zeta potential | 1 | 1 | 0.067 |
| Specific surface area | (derived from size) | 2 | 0.055 |
| Particle size | 2 | 3 | 0.053 |
| Dose | 4 | 4 | 0.045 |
| Surface functionalisation (NH₂) | (via charge) | 5 | 0.020 |
| Additive load | 3 | 6 | 0.014 |
| Exposure duration | 8 | 7 | 0.014 |
| Halogenated | 6 | 10 | 0.010 |
| Endotoxin not tested | 5 | 13 | 0.007 |
| Polymer identity (highest term) | 10 | 14 | 0.006 |

**Table 7 | Designed versus recovered feature ranking.** The pipeline recovers the top of the designed ordering and correctly places polymer identity last, satisfying the pre-specified recovery criterion.

![Figure 9](figures/fig7_shap_beeswarm.png)

**Figure 9 | SHAP beeswarm.** Each point is one held-out arm; horizontal position gives that feature's contribution to the predicted log-odds and colour encodes the feature value. Higher zeta potential and smaller particle size push predictions toward a positive outcome.

Dependence plots show the functional form behind those attributions: SHAP contribution rises monotonically with zeta potential, crossing zero near −25 mV, and falls with log particle size, crossing zero near 1 µm. Additive load shows a threshold-like increase above roughly 0.4, the region occupied by PVC and tire-wear particles.

![Figure 10](figures/fig9_shap_dependence.png)

**Figure 10 | SHAP dependence.** Contribution of (A) zeta potential, (B) log particle size, and (C) additive-load index, coloured by log dose.

![Figure 11a](figures/fig12_waterfall_pos.png)
![Figure 11b](figures/fig12_waterfall_neg.png)

**Figure 11 | Local explanations.** Waterfall decompositions for one positive (top) and one negative (bottom) held-out arm. These are illustrative single cases, not representative summaries.

### Feature-set ablation

The ablation is the second half of the validation.

| Feature set | k | CV ROC-AUC | SD | CV F1 |
|---|---|---|---|---|
| A. Polymer identity only | 8 | 0.5954 | 0.0165 | 0.2704 |
| B. Polymer descriptors only | 6 | 0.5954 | 0.0165 | 0.2704 |
| C. Particle physics only | 10 | 0.6892 | 0.0496 | 0.5741 |
| D. Exposure / context only | 9 | 0.5537 | 0.0455 | 0.4606 |
| E. Physics + exposure (no polymer at all) | 19 | **0.7304** | 0.0202 | **0.5993** |
| F. Full model | 33 | 0.7215 | 0.0191 | 0.5638 |
| G. Full minus polymer identity | 25 | 0.7148 | 0.0215 | 0.5762 |

**Table 8 | Feature-set ablation, Random Forest under grouped five-fold cross-validation.**

![Figure 12](figures/fig10_ablation.png)

**Figure 12 | Feature-set ablation.** Cross-validated ROC-AUC for nested feature subsets. Polymer identity alone barely exceeds chance; removing polymer information entirely does not reduce performance.

Polymer identity alone reaches AUC 0.595, barely above the 0.5 chance line, while particle physics alone reaches 0.689. Removing polymer identity from the full model costs 0.007 AUC, well within one standard deviation, and the model containing no polymer information at all scored numerically highest at 0.730. Both parts of the recovery criterion are therefore met.

Sets A and B produce identical results, which is expected and worth stating plainly: with only eight polymers, each mapping to a unique fixed descriptor vector, identity and descriptors are informationally equivalent, so the descriptor representation cannot be credited with anything the labels do not already carry. Separating them requires within-polymer descriptor variation, such as measured additive concentration or contact angle per batch, which the extraction protocol in Appendix 1 collects as recommended fields.

### Evidence-gap analysis

Applying the protocol to the published record produced a clear answer about feasibility.

At the aggregate level, Vojnits et al. screened Medline from 2011 to April 2025, narrowing 44,796 records to 234 original research articles reporting explicit neurotoxic endpoints, and concluded that most current studies use spherical polystyrene particles at supraphysiological concentrations<sup>36</sup>. Their model distribution is heavily skewed, with zebrafish (64 studies) and mice (47) dominating, across 34 invertebrate and 139 vertebrate studies<sup>36</sup>. Polymer diversity exists in that corpus but sits almost entirely outside mammalian systems, appearing as PET in *Drosophila*, PVC in African catfish, polyamide in crucian carp, and PE and PLA in zebrafish and earthworms<sup>36</sup>. A parallel PRISMA-ScR review identified 26 primary sources on neurodegenerative toxicity specifically<sup>37</sup>.

At the arm level, a pilot extraction of ten arms from two full-text primary studies returned polystyrene in ten of ten arms, zeta potential in zero of ten, a positive outcome in nine of ten, and only one arm codeable with high confidence from the text alone. Nine required either a figure panel for per-dose significance or resolution of a coding conflict.

Three structural obstacles follow. Polymer variance is near zero in the mammalian CNS literature, so the ablation contrast has nothing to compare. Zeta potential, the pipeline's strongest recovered predictor, is not routinely reported. And the near-total absence of negative arms, a direct consequence of publication bias, deprives a classifier of the second class it needs.

## Limitations

Validation on a synthetic benchmark establishes internal validity only. It demonstrates that the pipeline can recover a planted mechanism at this sample size and feature structure; it does not establish that the recovered ordering holds in nature, and no biological claim should be drawn from Part 1.

The benchmark's generative model is linear on the log-odds scale with additive effects and no interactions. Real dose-response relationships are frequently non-monotonic, and interactions between size and charge are plausible. A pipeline validated against an additive benchmark is not thereby validated for detecting interaction structure.

Additive load was recovered at rank six against a designed rank of three. This is a genuine partial failure and it identifies a real sensitivity limit: effects confined to a small subset of arms are under-detected at this sample size.

Descriptors are bulk-polymer constants assigned per polymer class rather than measured per batch, which is why feature sets A and B collapsed to identical results.

Outcome binarisation discards magnitude, so an arm reporting a 1.3-fold TNF-α increase and one reporting a 12-fold increase are coded identically. Extraction of fold-change effect sizes would permit a regression target and a more informative analysis.

Heterogeneity across model systems is treated as a covariate rather than a hierarchy, though cytokine responses in BV2 cells, iPSC-derived microglia, and in vivo mouse cortex are not commensurable. A mixed-effects formulation would be more defensible.

SHAP distributes credit among correlated features in ways that depend on the fitted model, so family-level aggregation is more trustworthy than any individual feature's rank, and neither is a causal effect estimate.

The evidence-gap analysis rests on two systematic reviews plus a ten-arm pilot. It is sufficient to establish that polymer variance and charge reporting are inadequate, but the precise number of usable arms in the field remains unknown pending full screening of the 234 identified studies.

## Discussion

Three results carry weight, and none of them is a performance number.

The first is that model choice was immaterial. No pairwise McNemar comparison approached significance, and the regularised linear model matched or beat Random Forest on held-out ROC-AUC and PR-AUC. This contradicts the study's first hypothesis and the pattern reported across applied clinical machine learning<sup>18,19</sup>. The applied lesson is that where an interpretable model performs comparably, it should be preferred outright rather than explained post hoc<sup>29</sup>. The K-Nearest Neighbors result is a further caution: competitive accuracy of 67.2% concealing a recall of 0.40, which would be unusable in any screening context.

The second is that the pipeline passed validation. It recovered charge, size, and dose in near-exact designed order, placed polymer identity last, and showed no loss of discrimination when polymer identity was dropped. That matters because it licenses a specific future inference. If this pipeline is later run on real extracted data and again finds no polymer effect, that null can be reported as evidence rather than dismissed as insensitivity, because the same analysis demonstrably detects a planted polymer-independent structure when one exists. The additive-load miss bounds that licence honestly: effects restricted to a small minority of arms may go undetected.

Independent support for the recovered ordering comes from the primary literature. Vojnits et al. report that positively charged, amine-functionalised polystyrene induced greater apoptosis, oxidative stress, and behavioural abnormality than neutral or negatively charged particles in zebrafish, and that NH₂-functionalised particles produced the most pronounced effects on development, lifespan, and neuronal integrity in *C. elegans*<sup>36</sup>. They likewise find particles of 20 to 100 nm most neurotoxic, through greater barrier crossing and brain accumulation<sup>36</sup>. Surface charge and size are the two variables the published evidence most consistently identifies as decisive, and they are the two the benchmark placed first and second by design and the pipeline recovered first and third. That convergence is not evidence that the benchmark is biologically accurate, but it does indicate the design was not arbitrary.

The third result is the evidence gap, and it is the one with immediate consequences. The question this pipeline was built to answer cannot currently be answered, because the mammalian CNS literature is polystyrene monoculture, zeta potential is rarely reported, and negative arms are largely unpublished. That is a finding about the field rather than about plastics, and it converts the project's original question into a concrete research agenda. The same review documents the field's internal inconsistencies, including mismatches between oxidative-stress markers and behavioural effects and absent dose-response relationships<sup>36</sup>, which compounds the problem.

Two practical recommendations follow, both cheap. Primary studies should report zeta potential in the exposure medium as standard, since it is the single variable most consistently implicated and its omission is the main obstacle to synthesis. And endotoxin testing should be reported, because the benchmark shows that an untested-endotoxin flag is detectable as a predictor, meaning contamination-driven false positives would be visible in a real dataset if the field recorded the information.

Finally, this analysis specifies the wet-lab study it cannot replace. The correct confirmatory experiment matches polymers on size distribution, shape, and surface area: cryomilled fragments size-fractionated to identical bins, dosed per unit surface area rather than per unit mass, screened for endotoxin, and run with paired particle-only and leachate-only arms. The prediction is explicit and falsifiable: under such matching, between-polymer differences in cytokine response should largely disappear, except for polymers with high leachable additive loads such as PVC and tire-wear particles, where the leachate arm should carry the effect.

## Conclusion

This study developed an interpretable machine-learning pipeline for testing whether microplastic polymer identity predicts neuroinflammation beyond particle size, surface charge, and additive content, validated it against a benchmark with a known generative mechanism, and then asked whether the published literature can supply the data it needs.

The pipeline passed validation. It recovered the designed ordering of surface charge, size, and dose, attributed 60.3% of importance to particle-level physics and 4.7% to polymer identity, and lost no discrimination when polymer identity was removed. Four classifiers performed indistinguishably, with the regularised linear model matching the ensemble, which argues for preferring the interpretable model directly.

The evidence-gap analysis returned a negative answer on feasibility. The mammalian central nervous system literature is dominated by spherical polystyrene, zeta potential is almost never reported, and published arms are overwhelmingly positive. The method is therefore ready and the data are not, which locates the bottleneck precisely and makes the next step unambiguous: full screening of the 234 identified neurotoxicity studies against the extraction protocol in Appendix 1, and reporting of zeta potential and endotoxin testing in new primary work.

## Declarations

**Ethics approval.** This study involved no human participants, no identifiable human data, and no animal experimentation. All data are either synthetic or derived from previously published aggregate results. Ethics committee approval was therefore not required.

**Data availability.** The benchmark dataset (`demo_dataset.csv`, 640 arms), its generator, the pilot extraction (`extracted_arms.csv`), the evidence map, and all derived result tables are provided as supplementary material and in the public repository.

**Code availability.** The complete analysis pipeline consists of two scripts, `build_dataset.py` and `run_analysis.py`, archived at https://github.com/aryavdas009-ctrl/microplastic-neuroinflammation-ml and permanently deposited at [DOI]. Random seeds are fixed at 21 throughout; the pipeline reproduces every table and figure in this manuscript in a single execution.

**Competing interests.** The authors declare no competing financial or non-financial interests.

**Author contributions.** A.D.: conceptualisation, methodology, software, formal analysis, visualisation, writing (original draft). R.C.: methodology, data curation, validation, writing (review and editing). Both authors read and approved the final manuscript.

## Appendix 1. Extraction codebook

One row per exposure arm. Save as `data/extracted_arms.csv` and run `python build_dataset.py --mode real`.

| Column | Type | Values / units | Extraction rule |
|---|---|---|---|
| `arm_id` | str | ARM0001… | Sequential |
| `study_id` | str | STU0001… | One per publication; **must** be shared across arms from the same paper |
| `pub_year` | int | year | Year of publication |
| `polymer` | cat | PS, PE, PP, PVC, PET, PU, TWP, PLA | Exclude blends; exclude arms where polymer is unstated |
| `size_nm` | float | nm | Mean or median reported diameter; if a range, use the geometric mean |
| `shape` | cat | sphere, fragment, fiber | As stated; default to sphere only if "beads"/"microspheres" is explicit |
| `surface` | cat | pristine, COOH, NH2, weathered | Weathered = UV-, thermally-, or environmentally aged |
| `zeta_mV` | float | mV | As reported in the exposure medium; if reported only in water, flag in notes |
| `dose_ug_mL` | float | µg/mL (in vitro) or µg/g bw/day (in vivo) | Convert; record original units in notes |
| `duration_h` | float | hours | Total exposure duration |
| `model_system` | cat | BV2, HMC3, iPSC_microglia, primary_mixed_glia, in_vivo_mouse | Add levels as needed |
| `endotoxin_tested` | 0/1 | n/a | 1 only if LAL or equivalent testing is explicitly reported |
| `leachate_control` | 0/1 | n/a | 1 if a particle-free leachate arm was included |
| `neuroinflammation` | 0/1 | n/a | 1 if ≥2 of {IL-1β, IL-6, TNF-α, IL-8, Iba-1/CD68, GFAP, NLRP3/NF-κB} significantly increased vs the study's own control |
| `notes` | str | free text | Unit conversions, ambiguities, exclusion reasoning |

**Optional but strongly recommended additions**, which would break the identity/descriptor equivalence reported in Table 8: `measured_additive_conc`, `measured_contact_angle`, `polydispersity_index`, and `tnf_fold_change` (enabling a regression target).

**Screening.** Search PubMed, Scopus, and Web of Science with a string of the form
`(microplastic* OR nanoplastic* OR polystyrene OR polyethylene OR "polyvinyl chloride" OR "tire wear") AND (neuroinflamm* OR microglia* OR astrocyt* OR neurotox* OR "blood-brain barrier")`.
Screen titles and abstracts in duplicate, report inter-rater agreement as Cohen's κ, follow PRISMA 2020 or PRISMA-ScR reporting<sup>33,34</sup>, and assess risk of bias with SYRCLE for animal studies<sup>35</sup>. Target 250+ arms; below roughly 150 the ablation will lack the power to distinguish sets F and G.

## Appendix 2. Polymer descriptor table

| Polymer | Density (g/cm³) | Monomer logP | T_g (°C) | Contact angle (°) | Halogenated | Additive-load index |
|---|---|---|---|---|---|---|
| PS | 1.05 | 2.95 | 100 | 95 | 0 | 0.20 |
| PE | 0.94 | 1.13 | −110 | 96 | 0 | 0.15 |
| PP | 0.90 | 1.77 | −10 | 102 | 0 | 0.20 |
| PVC | 1.38 | 1.62 | 80 | 90 | 1 | 0.55 |
| PET | 1.38 | 1.90 | 76 | 78 | 0 | 0.10 |
| PU | 1.20 | 1.50 | −50 | 85 | 0 | 0.35 |
| TWP | 1.15 | 3.20 | −60 | 100 | 0 | 0.75 |
| PLA | 1.25 | 0.40 | 60 | 80 | 0 | 0.10 |

Values are literature-typical bulk-polymer properties. The additive-load index is an ordinal 0–1 summary of typical plasticiser, stabiliser, and antioxidant content by mass and should be replaced with measured values where available.

## References

1. H. A. Leslie, M. J. M. van Velzen, S. H. Brandsma, A. D. Vethaak, J. J. Garcia-Vallejo, M. H. Lamoree. Discovery and quantification of plastic particle pollution in human blood. *Environment International*. Vol. 163, 107199, 2022. https://doi.org/10.1016/j.envint.2022.107199
2. R. Marfella, F. Prattichizzo, C. Sardu, et al. Microplastics and nanoplastics in atheromas and cardiovascular events. *New England Journal of Medicine*. Vol. 390, pg. 900–910, 2024. https://doi.org/10.1056/NEJMoa2309822
3. P. J. Landrigan. Plastics, fossil carbon, and the heart. *New England Journal of Medicine*. Vol. 390, pg. 948–950, 2024. https://doi.org/10.1056/NEJMe2400683
4. A. J. Nihart, M. A. Garcia, E. El Hayek, et al. Bioaccumulation of microplastics in decedent human brains. *Nature Medicine*. Vol. 31, pg. 1114–1119, 2025. https://doi.org/10.1038/s41591-024-03453-1
5. F. A. Monikh, D. Materić, E. Valsami-Jones, et al. Challenges in studying microplastics in human brain. *Nature Medicine*. Vol. 31, pg. 4034–4035, 2025. https://doi.org/10.1038/s41591-025-04045-3
6. V. Kopatz, K. Wen, T. Kovács, et al. Micro- and nanoplastics breach the blood–brain barrier: biomolecular corona's role revealed. *Nanomaterials*. Vol. 13, 1404, 2023. https://doi.org/10.3390/nano13081404
7. W. Kwon, D. Kim, H.-Y. Kim, et al. Microglial phagocytosis of polystyrene microplastics results in immune alteration and apoptosis in vitro and in vivo. *Science of the Total Environment*. Vol. 807, 150817, 2022. https://doi.org/10.1016/j.scitotenv.2021.150817
8. S. Shan, Y. Zhang, H. Zhao, T. Zeng, X. Zhao. Polystyrene nanoplastics penetrate across the blood–brain barrier and induce activation of microglia in the brain of mice. *Chemosphere*. Vol. 298, 134261, 2022. https://doi.org/10.1016/j.chemosphere.2022.134261
9. Y. M. M. Paing, Y. Eom, G. B. Song, et al. Neurotoxic effects of polystyrene nanoplastics on memory and microglial activation: insights from in vivo and in vitro studies. *Science of the Total Environment*. Vol. 924, 171681, 2024. https://doi.org/10.1016/j.scitotenv.2024.171681
10. Nano- and microplastics in the brain: an emerging threat to neural health. *PMC12429919*, 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC12429919/
11. Overall effects of microplastics on brain. *Frontiers in Toxicology*. Vol. 3, 1619096, 2025. https://doi.org/10.3389/ftox.2025.1619096
12. A novel risk factor for dementia: chronic microplastic exposure. *Frontiers in Neurology*. Vol. 16, 1581109, 2025. https://doi.org/10.3389/fneur.2025.1581109
13. Impact of micro- and nanoplastics exposure on human health: focus on neurological effects from ingestion. *Frontiers in Public Health*. Vol. 13, 1681776, 2025. https://doi.org/10.3389/fpubh.2025.1681776
14. The neurotoxic threat of micro- and nanoplastics: evidence from in vitro and in vivo models. *PMC12408696*, 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC12408696/
15. Pulmonary toxicity assessment of polypropylene, polystyrene, and polyethylene microplastic fragments in mice. *PMC10959865*, 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC10959865/
16. Pulmonary toxicity of polystyrene, polypropylene, and polyvinyl chloride microplastics in mice. *PMC9694469*, 2022. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9694469/
17. Amine-modified polystyrene particles induce surface chemistry-driven immunotoxicity in microglia: protective effects of trolox. *Ecotoxicology and Environmental Safety*, 2026. https://doi.org/10.1016/j.ecoenv.2026.100849
18. A. S. Alatrany, W. Khan, A. Hussain, H. Kolivand, D. Al-Jumeily. An explainable machine learning approach for Alzheimer's disease classification. *Scientific Reports*. Vol. 14, 2024. https://doi.org/10.1038/s41598-024-51985-w
19. H. Wang, L. Sheng, S. Xu, et al. Develop a diagnostic tool for dementia using machine learning and non-imaging features. *Frontiers in Aging Neuroscience*. Vol. 14, 945274, 2022. https://doi.org/10.3389/fnagi.2022.945274
20. C.-W. Lee, L.-F. Hsu, I.-L. Wu, et al. Exposure to polystyrene microplastics impairs hippocampus-dependent learning and memory in mice. *Journal of Hazardous Materials*. Vol. 430, 128431, 2022. https://doi.org/10.1016/j.jhazmat.2022.128431
21. B. Jeong, J. Y. Baek, J. Koo, et al. Maternal exposure to polystyrene nanoplastics causes brain abnormalities in progeny. *Journal of Hazardous Materials*. Vol. 426, 127815, 2022. https://doi.org/10.1016/j.jhazmat.2021.127815
22. Neurotoxicity of micro- and nanoplastics: a comprehensive review of central nervous system impacts. *Environment & Health (ACS)*, 2025. https://doi.org/10.1021/envhealth.5c00087
23. G. F. Schirinzi, I. Pérez-Pomeda, J. Sanchís, C. Rossini, M. Farré, D. Barceló. Cytotoxic effects of commonly used nanomaterials and microplastics on cerebral and epithelial human cells. *Environmental Research*. Vol. 159, pg. 579–587, 2017. https://doi.org/10.1016/j.envres.2017.08.043
24. N. B. Hartmann, T. Hüffer, R. C. Thompson, et al. Are we speaking the same language? Recommendations for a definition and categorization framework for plastic debris. *Environmental Science & Technology*. Vol. 53, pg. 1039–1047, 2019. https://doi.org/10.1021/acs.est.8b05297
25. L. Breiman. Random forests. *Machine Learning*. Vol. 45, pg. 5–32, 2001. https://doi.org/10.1023/A:1010933404324
26. S. M. Lundberg, S.-I. Lee. A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 2017. https://arxiv.org/abs/1705.07874
27. S. M. Lundberg, G. Erion, H. Chen, et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*. Vol. 2, pg. 56–67, 2020. https://doi.org/10.1038/s42256-019-0138-9
28. V. Vimbi, N. Shaffi, M. Mahmud. Interpreting artificial intelligence models: a systematic review on the application of LIME and SHAP in Alzheimer's disease detection. *Brain Informatics*, 2024. https://doi.org/10.1186/s40708-024-00222-1
29. C. Rudin. Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*. Vol. 1, pg. 206–215, 2019. https://doi.org/10.1038/s42256-019-0048-x
30. T. Saito, M. Rehmsmeier. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE*. Vol. 10, e0118432, 2015. https://doi.org/10.1371/journal.pone.0118432
31. T. M. Cover, P. E. Hart. Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*. Vol. 13, pg. 21–27, 1967. https://doi.org/10.1109/TIT.1967.1053964
32. F. Pedregosa, G. Varoquaux, A. Gramfort, et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*. Vol. 12, pg. 2825–2830, 2011.
33. M. J. Page, J. E. McKenzie, P. M. Bossuyt, et al. The PRISMA 2020 statement: an updated guideline for reporting systematic reviews. *BMJ*. Vol. 372, n71, 2021. https://doi.org/10.1136/bmj.n71
34. A. C. Tricco, E. Lillie, W. Zarin, et al. PRISMA extension for scoping reviews (PRISMA-ScR): checklist and explanation. *Annals of Internal Medicine*. Vol. 169, pg. 467–473, 2018. https://doi.org/10.7326/M18-0850
35. C. R. Hooijmans, M. M. Rovers, R. B. M. de Vries, M. Leenaars, M. Ritskes-Hoitinga, M. W. Langendam. SYRCLE's risk of bias tool for animal studies. *BMC Medical Research Methodology*. Vol. 14, 43, 2014. https://doi.org/10.1186/1471-2288-14-43
36. K. Vojnits, A. de León, J. Gibon, P. Barker, M. Mahmoudi, S. Pakpour. A systematic review of the potential neurotoxicity of micro- and nanoplastics: the known and unknown. *Particle and Fibre Toxicology*. Vol. 22, 29, 2025. https://doi.org/10.1186/s12989-025-00647-4
37. V. Chulkov, M. Gasanov, V. Isakov, A. Denisenko, C. Nwosu, S. Rodkin. Molecular and cellular effects of microplastics and nanoplastics in the pathogenesis of cardiovascular, nervous, urinary, digestive, and reproductive system diseases: a global systematic review. *International Journal of Molecular Sciences*. Vol. 26, 11194, 2025. https://doi.org/10.3390/ijms262211194
