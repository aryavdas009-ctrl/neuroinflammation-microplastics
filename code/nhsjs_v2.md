%%TITLE%%

%%AUTHORS%%

## Abstract

**Background and objective.** Micro- and nanoplastics have been confirmed in human brain tissue, and reviews assert that different polymers carry different neuroinflammatory potential. Polymer identity is confounded with particle size, charge, and additive content, so the claim is untested. This study asks whether an interpretable machine-learning pipeline can separate those influences, and whether the published literature can supply the data such a pipeline needs. **Methods.** A benchmark generator was built in which the true mechanism is known in advance and the direct effect of polymer identity is tunable. Four classifiers were compared on out-of-fold predictions under study-grouped cross-validation, with paired DeLong tests, pre-specified equivalence testing, study-clustered bootstrap intervals, and SHapley Additive exPlanations. A graded series of 510 independently generated benchmarks, spanning polymer effects from zero to strong across uniform, single-polymer, interaction, nonlinear, and realistic study structures, established detection power. **Results.** Removing only the polymer indicator columns, the contrast such analyses conventionally use, had no power to detect a planted polymer effect at any strength tested, because fixed descriptor vectors re-encode polymer identity. Removing identity and descriptors together reached 77% power at the strongest effect but only 40% under realistic study structure with missing measurements. Paired DeLong tests found genuine differences between classifiers, and only one pair met a pre-set equivalence margin. Attribution assigned 5.4% of importance to polymer identity. **Conclusions.** The pipeline can detect only large polymer effects, and under literature-like conditions cannot support a null claim at all, locating the limiting constraint in measurement reporting rather than analysis.

**Keywords:** microplastics; nanoplastics; neuroinflammation; explainable artificial intelligence; SHAP; simulation benchmark; statistical power; evidence gap

## Introduction

### Background and context

Plastic production exceeds 400 million tonnes per year, and the fragments it leaves behind are measurable in air, water, food, and human tissue. Detection of micro- and nanoplastics in human blood established systemic circulation[[leslie]], detection in atheroma tissue linked particle burden to cardiovascular events[[marfella]], and in 2025 several complementary analytical methods confirmed micro- and nanoplastics in human kidney, liver, and frontal cortex, with brain tissue carrying a disproportionate share of polyethylene and greater accumulation in decedents with a documented dementia diagnosis[[nihart]]. The analytical basis for those quantifications has been contested[[monikh]], which is reason to treat the field's numbers with care.

Neuroinflammation is the mechanism most often proposed to connect particle burden to neurological harm. Micro- and nanoplastics cross the blood-brain barrier in a process modulated by the biomolecular corona acquired in biological fluid[[kopatz]], and once in the parenchyma are taken up by microglia and astrocytes. Experimental work reports microglial phagocytosis followed by immune alteration and apoptosis[[kwon]], microglial activation after barrier penetration in mice[[shan]], memory deficits accompanying microglial activation[[paing]], and oxidative stress across cellular and whole-animal models[[song]]. Human astrocytes exposed to polystyrene upregulate IL-6, TNF-alpha, and NF-kB1[[kiran]]. Functional consequences in rodents include impaired hippocampus-dependent learning[[lee]].

### Problem statement and rationale

Reviews state that different polymer compositions elicit distinct activation patterns, implying polymer-specific risk[[chulkov]]. The claim is untested in a strict sense, because "polymer type" bundles co-varying variables: chemistry, size, shape, surface charge, and additive cargo. Positively charged amine-functionalised polystyrene produces greater apoptosis and oxidative stress than neutral or negatively charged particles of the same polymer[[vojnits]], so a comparison of two polymers whose preparations differ in diameter and charge has compared preparations, not polymers.

Three features of the literature entrench the confound. A systematic review screening 44,796 records to 234 original articles with explicit neurotoxic endpoints concluded that most use spherical polystyrene at supraphysiological concentrations, with zebrafish and mice dominating[[vojnits]]. Polymer diversity in that corpus sits largely outside mammalian systems, appearing as polyethylene terephthalate in *Drosophila*, polyvinyl chloride in African catfish, and polyethylene and polylactic acid in zebrafish[[vojnits]]. The few direct neural comparisons use preparations differing in more than chemistry[[schirinzi]]. And standardised particle characterisation frameworks exist but are unevenly adopted[[hartmann]].

### Theoretical framework and the estimand

Two distinct quantities can be meant by a polymer-specific effect, and they demand different analyses.

The **total effect** of choosing a polymer formulation includes everything that choice sets in motion. Polymer chemistry shapes surface energy, charge, morphology, protein adsorption, degradation rate, and additive release, and these are pathways by which composition acts rather than confounders to be removed. Matching on particle properties would block those pathways and understate the effect.

The **controlled direct effect** is what remains of polymer chemistry once every measurable particle property is held fixed. It answers whether chemistry matters beyond what characterisation already captures.

This study targets the controlled direct effect, and the distinction governs interpretation throughout[[vanderweele]]. The causal structure assumed is: intrinsic polymer chemistry, together with manufacturing and weathering, determines measured particle properties (size, shape, charge, surface area) and additive release; those properties drive the inflammatory response; and chemistry may additionally act through pathways not captured by measurement. Only that last arrow is the target. A small controlled direct effect therefore does **not** mean polymer composition is biologically unimportant; it means chemistry adds little once characterisation is accounted for. Reporting a small value also requires demonstrating that the analysis could have detected a large one, which is why a positive control is central to this work.

### Objectives and hypotheses

The study has two objectives. First, to build and characterise a pipeline capable of estimating the controlled direct effect, establishing its detection power against benchmarks where the truth is known. Second, to assess whether the published literature can currently supply the data that pipeline requires.

Three hypotheses were specified. H1: measured particle properties dominate attribution over polymer identity. H2: ensemble methods outperform linear and instance-based baselines, following clinical tabular machine learning[[alatrany]][[wang]]. H3: the published mammalian literature is too polymer-homogeneous to support the analysis.

### Scope, limitations, and methodology overview

The scope is computational. No new laboratory exposures were performed, no biological claim is drawn from simulation, and the literature component is a feasibility exercise rather than a systematic review. The approach is to generate benchmark datasets from documented mechanisms, run an interpretable classification and attribution pipeline on them, quantify how large a polymer effect must be before the pipeline reliably detects it, and then compare those data requirements against what published studies report.

## Methods

### Research design

The study is a simulation experiment with a secondary feasibility extraction. The unit of analysis is the **exposure arm**: one polymer tested under one set of conditions in one model system, with one reported inflammatory outcome. Publications contribute several arms, so all splitting, cross-validation, and resampling is grouped at the study level.

### Sample

Two primary benchmarks of 640 arms across roughly 176 study identifiers were generated. **B1 (complete measurement)** includes batch-level variation in descriptors. **B2 (realistic)** adds study-level random intercepts (SD 0.55 log-odds), within-study clustering of particle preparation, and missingness in zeta potential that depends on polymer, surface chemistry, model system, and publication year rather than occurring at random. Under B2, 73% of arms lack a zeta value, close to the complete absence observed in real extraction. A further 510 datasets were generated for the power analysis.

### Variables and measurements

The outcome is binary: an arm is coded 1 when a significant increase relative to the study's own vehicle control is reported in at least two of IL-1beta, IL-6, TNF-alpha, IL-8, Iba-1/CD68 immunoreactivity, GFAP immunoreactivity, or NLRP3/NF-kB activation.

Features fall in four families (Table 2). Specific surface area is computed as SSA = 6/(rho*d) under a spherical approximation; because fragments and fibres are included and that approximation misstates their accessible area, size and SSA are treated as a **single feature group** in all importance analyses rather than as independent predictors.

Endotoxin is represented by three separate variables, since they are not interchangeable: the latent contamination level, whether a test was performed, and whether a result was reported. The simulated outcome depends on the latent level only. Reporting is correlated with the latent level at a tunable strength (0.7 by default) and is possible only when a test was performed, so the generator does not assume that failure to report implies contamination.

### Procedure: benchmark construction

A benchmark is useful only if its mechanism is fixed in advance and written down (Table 1). The outcome is drawn from a Bernoulli distribution whose log-odds are a specified function of arm properties. Sampling is deliberately unrepresentative in ways that mirror the literature: polystyrene is over-represented at 44% of arms, polystyrene arms skew smaller, and tire-wear arms are always fragments.

The direct effect of polymer identity is a **tunable parameter**, set to zero in the primary benchmarks and varied from zero to strong in the power analysis. Four shapes were used: uniform across polymers, restricted to a single polymer, expressed only through an interaction with particle size, and combined with a non-monotonic dose response and a size-by-charge interaction. Because each polymer in the base generator carries a fixed descriptor vector, descriptors re-encode identity exactly; batch-level variation (SD 0.15 on additive load, with proportional variation in contact angle) was added so the two are no longer informationally equivalent.

### Procedure: models

Four classifiers were compared: Logistic Regression (C = 0.1), K-Nearest Neighbors (k = 39)[[cover]], a Decision Tree (depth 2), and Random Forest (200 trees, depth 12)[[breiman]]. Continuous features were standardised inside a pipeline so scaling is fitted on training folds only. Predictions are out-of-fold under five-fold study-grouped cross-validation, so no study contributes to both the fitting and the evaluation of a given prediction.

### Data analysis

Discrimination is reported as ROC-AUC and precision-recall AUC, since accuracy is misleading under class imbalance[[saito]]. **Differences in AUC are tested with the paired DeLong method**[[delong]][[sunxu]], not with McNemar's test, which compares classification errors at one threshold and does not bear on ranking performance. Where equivalence is claimed, it is established by two one-sided tests against a margin of 0.05 AUC units specified before analysis[[schuirmann]]; a non-significant difference test is never treated as evidence of equivalence.

**Uncertainty is quantified by resampling studies, not arms.** Each bootstrap replicate draws study identifiers with replacement and takes all arms from the drawn studies, preserving within-publication dependence. Arm-level resampling is reported alongside for comparison.

SHAP values[[lundberg17]][[lundberg20]] were computed with a tree explainer on the fitted Random Forest. Family attribution is derived explicitly: the mean absolute SHAP value is computed per feature, features are partitioned into four mutually exclusive families covering every column (verified programmatically), family totals are summed, and each is divided by the total over all features. Shares therefore sum to 100% by construction. Confidence intervals come from 500 study-clustered bootstrap replicates of the attribution.

The polymer contrast is reported two ways. **Delta-identity** removes only the polymer indicator columns. **Delta-polymer-information** removes the indicators and the polymer descriptors together. Detection power is the proportion of replicates whose statistic exceeds the 95th percentile of the null distribution obtained from zero-effect replicates of the same scenario, which also fixes the false-positive rate by construction.

### Literature component

This component is explicitly **secondary and preliminary**. No independent systematic search was conducted; no PRISMA flow diagram, eligibility table, or risk-of-bias assessment is claimed. Aggregate characterisation is taken from two published reviews[[vojnits]][[chulkov]], and all screening counts quoted belong to those reviews rather than to this analysis. A ten-arm feasibility extraction was performed on two primary studies retrievable in full text[[song]][[kiran]], each arm carrying a DOI and an explicit confidence flag recording whether a value could be read from the text or required a figure panel.

### Ethical considerations

The study involved no human participants, no identifiable data, and no animal experimentation. All data are simulated or derived from published aggregate results.

### Software

Python 3.12 with scikit-learn 1.9.1[[pedregosa]], NumPy, pandas, SciPy, and SHAP 0.54.1. Seeds are fixed at 21. The pipeline reproduces every table and figure in a single execution.

## Results

### Benchmark composition

Figure 1 shows the composition of B1: a positive-outcome rate of 39.5%, the polystyrene skew, and the within-polymer spread in additive loading that makes descriptors distinguishable from identity.

| Designed effect | Coefficient |
|---|---|
| Zeta potential (per mV) | +0.042 |
| Particle size (per log10 nm) | -1.15 |
| Additive-load index | +1.35 |
| Dose (per log10 unit) | +0.62 |
| Latent endotoxin level (per SD) | +0.45 |
| Halogenated polymer | +0.42 |
| Weathered surface | +0.34 |
| Non-spherical shape | +0.30 |
| Exposure duration (per log10 h) | +0.28 |
| Leachate control present | -0.22 |
| Study random intercept (B2 only) | SD 0.55 |
| Polymer identity direct effect | tunable, 0 in B1 and B2 |

![](f1_benchmark.png)

**Figure 1.** Benchmark composition. (A) Outcome balance in B1. (B) Arms per polymer, reproducing the polystyrene skew of the published literature. (C) Within-polymer spread in additive loading for two polymers, which breaks the exact correspondence between polymer identity and its descriptors.

**Table 1.** Designed generative mechanism, on the log-odds scale. Values are fixed before analysis.

| Family | Features | Encoding |
|---|---|---|
| Polymer identity | PS, PE, PP, PVC, PET, PU, tire-wear, PLA | one-hot (8) |
| Polymer descriptors | density, monomer logP, glass-transition temperature, contact angle, halogenated, additive load | continuous and binary (6) |
| Particle physics | log size, log specific surface area, zeta potential, zeta missingness, shape, surface chemistry | continuous and one-hot (11-12) |
| Exposure and context | log dose, log duration, model system, endotoxin tested, endotoxin reported, leachate control | continuous and one-hot (11) |

**Table 2.** Feature inventory. B1 has 35 features and B2 has 36, the extra column being the zeta missingness indicator. The four families are mutually exclusive and jointly cover every column.

### Model comparison

Logistic Regression achieved the highest ROC-AUC on B1 (0.756) and Random Forest on B2 (0.714), where missing measurements and study effects penalise the linear model (Table 3, Figures 2 and 3).

| Benchmark | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Clustered 95% CI |
|---|---|---|---|---|---|---|---|---|
| B1 | Logistic Regression | 0.697 | 0.644 | 0.522 | 0.576 | 0.756 | 0.684 | 0.713-0.790 |
| B1 | K-Nearest Neighbors | 0.686 | 0.631 | 0.494 | 0.554 | 0.702 | 0.587 | 0.662-0.739 |
| B1 | Decision Tree | 0.608 | 0.505 | 0.411 | 0.453 | 0.618 | 0.482 | 0.574-0.665 |
| B1 | Random Forest | 0.673 | 0.613 | 0.470 | 0.532 | 0.730 | 0.655 | 0.688-0.769 |
| B2 | Logistic Regression | 0.698 | 0.613 | 0.405 | 0.488 | 0.699 | 0.568 | 0.657-0.740 |
| B2 | K-Nearest Neighbors | 0.684 | 0.692 | 0.198 | 0.308 | 0.671 | 0.529 | 0.632-0.708 |
| B2 | Decision Tree | 0.666 | 0.544 | 0.352 | 0.428 | 0.632 | 0.453 | 0.590-0.675 |
| B2 | Random Forest | 0.684 | 0.591 | 0.357 | 0.445 | 0.714 | 0.551 | 0.675-0.752 |

**Table 3.** Out-of-fold performance under study-grouped cross-validation. Intervals are study-clustered bootstrap percentiles.

Paired DeLong tests identify real differences (Table 4). On B1, Logistic Regression exceeds K-Nearest Neighbors (difference 0.055, p = 0.0007) and the Decision Tree (0.138, p < 0.0001). Only the Logistic Regression and Random Forest pair met the pre-specified equivalence margin of 0.05 AUC units, on both benchmarks. Every other pair is either significantly different or inconclusive, meaning neither difference nor equivalence is established.

| Benchmark | Comparison | Difference in AUC | DeLong p | Equivalent within 0.05 |
|---|---|---|---|---|
| B1 | Logistic vs KNN | +0.055 | 0.0007 | no |
| B1 | Logistic vs Decision Tree | +0.138 | <0.0001 | no |
| B1 | Logistic vs Random Forest | +0.027 | 0.018 | yes |
| B1 | KNN vs Random Forest | -0.028 | 0.102 | no (inconclusive) |
| B2 | Logistic vs Random Forest | -0.016 | 0.277 | yes |
| B2 | KNN vs Random Forest | -0.043 | 0.021 | no |
| B2 | Decision Tree vs Random Forest | -0.082 | <0.0001 | no |

![](f2_discrimination.png)

**Figure 2.** Discrimination on B1. (A) Receiver-operating-characteristic curves from out-of-fold predictions. (B) Precision-recall curves; the dashed line marks the positive-class base rate.

![](f3_model_auc.png)

**Figure 3.** ROC-AUC by model on both benchmarks, with study-clustered bootstrap intervals.

**Table 4.** Paired DeLong tests and two one-sided equivalence tests.

Study-clustered and arm-level bootstrap intervals were similar in this design, with width ratios from 0.83 to 1.07. Clustering mattered less than anticipated because the 640 arms are spread across roughly 176 studies, leaving few arms per cluster.

### Attribution

Family shares sum to 100% by construction (Figure 4). On B1, particle physics takes 41.7% (95% CI 40.5-42.8), exposure and context 30.2% (29.3-31.0), polymer descriptors 22.7% (22.0-23.6), and polymer identity 5.4% (5.2-5.6). On B2 the ordering is unchanged at 44.9%, 28.7%, 21.3%, and 5.1%. The descriptor share is substantial because additive load is a genuine causal driver in the generator and is a descriptor, not because chemistry is acting through some unmeasured route.

![](f4_shap_families.png)

**Figure 4.** SHAP attribution by feature family, with study-clustered bootstrap intervals. Shares sum to 100% by construction.

Grouped removal confirms the ranking without splitting credit between two encodings of the same signal: removing size and specific surface area together costs 0.052 AUC on B1 and 0.054 on B2, while removing zeta potential costs 0.020 on B1 and 0.007 on B2, the drop reflecting its 73% missingness there.

### The ablation contrast is not valid as conventionally constructed

This is the study's principal methodological finding (Figure 5). Removing only the polymer indicator columns changes AUC by +0.005 on B1 and -0.004 on B2. Removing indicators and descriptors together changes it by +0.018 and +0.034. The first contrast is near zero not because polymer information is absent but because the fixed descriptor vector re-encodes polymer identity exactly, so dropping the indicators removes no information at all.

![](f5_ablation_contrasts.png)

**Figure 5.** The two ablation contrasts. Removing only the polymer indicator columns leaves performance unchanged because the descriptors re-encode identity; removing both together reveals the information actually present.

The power analysis quantifies the consequence (Table 5, Figures 6 and 7). Across 510 independently generated benchmarks, the indicator-only contrast never exceeded 23% power at any planted effect, remaining near its 7% false-positive rate even when polymer identity carried a strong direct effect. **A null result from that contrast is uninformative.**

| Scenario | Planted effect (SD log-odds) | Power, indicators only | Power, indicators + descriptors |
|---|---|---|---|
| Uniform | 0.00 | 0.07 | 0.07 |
| Uniform | 0.30 | 0.13 | 0.30 |
| Uniform | 0.75 | 0.07 | 0.63 |
| Uniform | 1.00 | 0.23 | 0.77 |
| Single polymer | 0.50 | 0.20 | 0.57 |
| Single polymer | 1.00 | 0.23 | 0.83 |
| Interaction | 1.00 | 0.10 | 0.33 |
| Nonlinear | 0.50 | 0.10 | 0.47 |
| Realistic | 0.50 | 0.07 | 0.07 |
| Realistic | 1.00 | 0.10 | 0.40 |

![](f6_power.png)

**Figure 6.** Detection power. (A) The indicator-only contrast never rises meaningfully above its false-positive rate, while the corrected contrast responds to effect size. (B) The corrected contrast across all five scenarios; the dashed line marks 80% power.

![](f7_recovery.png)

**Figure 7.** Effect-size recovery for the corrected contrast, mean and standard deviation over 30 replicates per cell.

**Table 5.** Detection power over 30 replicates per cell. The zero-effect rows give the false-positive rate, fixed at the 95th percentile of the null by construction.

The valid contrast is calibrated and responsive, but not strong. It reaches 80% power only for a single-polymer effect of about 1.0 SD on the log-odds scale. Effects expressed through an interaction with particle size are poorly detected, reaching 33% at the strongest level tested. Most consequentially, under the realistic benchmark with study random effects and missing measurements, power collapses to 7% at a moderate effect and 40% at a strong one. H1 is supported; H2 is not, since the ensemble did not dominate; H3 is addressed below.

### Literature feasibility

Aggregate characterisation from two published reviews indicates the field is dominated by spherical polystyrene, with zebrafish and mice the common models and polymer diversity concentrated outside mammalian systems[[vojnits]][[chulkov]]. The ten-arm feasibility extraction returned polystyrene in ten of ten arms, zeta potential in zero of ten, and one arm codeable with high confidence from text alone, the remainder requiring figure panels or raising a coding conflict. One in vivo arm showed unambiguous microglial activation by Iba-1 but coded negative under the two-marker rule because no second eligible endpoint was reported, exposing a defect in that rule.

Ten arms from two studies cannot characterise a literature of 234 studies, and these observations are reported as a feasibility result only. In particular, the preponderance of positive outcomes in this sample is **not** evidence of publication bias; establishing that would require a systematic assessment of reporting patterns that was not undertaken here.

## Discussion

Three findings carry weight.

The first is methodological and the most consequential. The ablation contrast conventionally used to ask whether a categorical identity matters beyond its attributes is invalid whenever those attributes determine the category. Each polymer carries a fixed descriptor vector, so descriptors are a bijective re-encoding of identity, and removing the indicator columns removes nothing. The power analysis shows this is not a theoretical quibble: with a strong polymer effect deliberately planted, the contrast returned the same value as under the null. Any study using that contrast to argue a category is unimportant has demonstrated nothing, and the correct contrast removes the category and its derived attributes together.

The second is that model comparison requires the right test. McNemar's test compares classification errors at one threshold and cannot support claims about discrimination. Under paired DeLong tests, several classifier differences are real. And because a failure to reject is not evidence of equivalence, equivalence was assessed against a margin fixed in advance; only one pair met it. H2 was not supported, but the reason is instructive: outcomes in B1 are generated as a linear function on the log-odds scale, which matches the logistic model by construction. On B2, where missingness and study effects break that match, Random Forest leads instead. Model rankings here reflect the generator as much as the models.

The third concerns what the pipeline can and cannot license. It detects large polymer effects and is calibrated at its nominal false-positive rate, so a null result is interpretable within bounds that are now quantified. Those bounds are narrow. Interaction-shaped effects are poorly detected, and under realistic study structure with missing zeta measurements the analysis is close to blind at moderate effect sizes. A null from this pipeline applied to present-day literature data would therefore say more about the data than about plastics.

That conclusion depends on the estimand. The quantity estimated is the controlled direct effect of polymer chemistry given measured particle properties. A small value does not mean polymer composition lacks biological significance, because chemistry acts substantially through the very properties being held fixed. Reported attribution is consistent with this: the descriptor family takes 22.7%, and additive load, a chemistry-determined quantity, is among the strongest drivers by design.

The practical recommendations are narrow and cheap. Primary studies should report zeta potential in the exposure medium as standard, since its absence is the single largest obstacle to synthesis and its 73% missingness in the realistic benchmark is what drives power toward zero. Endotoxin testing should be reported as three separate facts: whether a test was performed, what level was measured, and the assay used. And characterisation should follow an established framework[[hartmann]] so that size, shape, and surface descriptors are extractable at all.

Several limitations bound these conclusions. Simulation establishes internal validity only; no biological claim follows from Part 1. The generator remains a simplification, with additive effects on the log-odds scale except in the explicitly nonlinear scenarios, and real dose-response relationships may be non-monotonic in ways not modelled. Descriptors are assigned per polymer class with added batch noise rather than measured per preparation. The binary outcome discards magnitude, and its two-marker rule makes the label depend on how many endpoints a study measured, a defect the feasibility extraction demonstrated concretely; a continuous fold-change outcome with endpoint type and study identity modelled explicitly would be preferable and is the natural next step. The endpoints pooled under that label are not biologically interchangeable, since transcription, secretion, immunoreactivity, and pathway activation reflect different processes. No inter-extractor agreement could be computed for a single-extractor pilot. SHAP distributes credit among correlated features in model-dependent ways, so family aggregation is more trustworthy than individual ranks and neither is a causal estimate. And the literature component is secondary throughout.

## Conclusion

### Restatement of key findings

An interpretable pipeline for estimating the controlled direct effect of microplastic polymer chemistry was built and characterised against benchmarks with known mechanisms. The conventional ablation contrast proved incapable of detecting a polymer effect of any size, because polymer descriptors re-encode polymer identity. The corrected contrast is calibrated but reaches 80% power only for large effects, and under realistic study structure with missing measurements its power falls to 40% at the strongest effect tested. Classifier differences that an inappropriate test had rendered invisible are real under paired DeLong testing, and only one classifier pair met a pre-specified equivalence margin.

### Implications and significance

The invalid-ablation result generalises beyond this topic. Wherever a categorical label is accompanied by attributes that determine it, removing the label alone tests nothing, and conclusions of the form "the category adds no information" drawn that way are unsupported. For microplastic neurotoxicology specifically, the work replaces an assertion about polymers with a quantified statement about what present data can establish.

### Connection to objectives

Both objectives were met, though not with the results anticipated. The pipeline was characterised, but its sensitivity proved lower than expected and the hypothesis favouring ensemble methods was not supported. The literature assessment was completed at a feasibility level rather than the systematic level originally envisaged, which is itself a finding about accessibility.

### Recommendations

Future work should extend the extraction across the studies identified in published reviews, recording fold-change effect sizes so a continuous outcome replaces the binary one, with dual extraction and agreement statistics. The confirmatory laboratory experiment this analysis specifies would match polymers on size distribution, shape, and surface area using cryomilled fragments size-fractionated to identical bins, dosed per unit surface area, screened for endotoxin, and run with paired particle-only and leachate-only arms, with the leachate arms controlled for extraction procedure and medium composition. The prediction is falsifiable: under such matching, between-polymer differences should largely disappear except where leachable additive loads are high.

### Limitations

The limitations are set out in the Discussion and concern the simulated nature of Part 1, the simplifications in the generator, the binary outcome definition, and the preliminary status of the literature component.

### Closing thought

A method that is ready before its data are is an unusual position for a field to occupy, and a fortunate one, because the obstacles identified here are reporting conventions rather than physical limits, and conventions can change within a single editorial cycle.

%%ACKNOWLEDGMENTS%%

## References

%%REFERENCES%%
