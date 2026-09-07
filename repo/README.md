# Explainable Machine Learning for Predicting Microplastic-Induced Neuroinflammation

Analysis code, data, and figures for the manuscript of the same name.

**Authors:** Aryav Das (Northview High School, Georgia) · Rishik Chakraborty (Summit High School, Tennessee)

---

## What this is

Published microplastic exposure experiments are encoded as a structured tabular dataset, one row per exposure arm, and four interpretable classifiers are used to ask which properties of a plastic particle predict whether that arm reported a neuroinflammatory response. A feature-set ablation tests whether polymer identity adds predictive information beyond measurable physicochemistry.

## Repository layout

```
.
├── README.md                  this file
├── LICENSE                    MIT (code)
├── requirements.txt           pinned Python dependencies
├── .gitignore
├── code/
│   ├── build_dataset.py       constructs the dataset (simulate | real mode)
│   └── run_analysis.py        models, metrics, SHAP, ablation, all figures
├── data/
│   ├── demo_dataset.csv       simulated demonstration dataset (640 arms)
│   ├── extracted_arms.csv     REAL extracted data — you create this
│   └── extraction_template.csv  empty file with the correct column headers
├── figures/                   all 12 manuscript figures (PNG, 150 dpi)
├── results/                   result tables (CSV) and summary.json
└── paper/                     manuscript source and PDF
```

## Reproducing the analysis

Requires Python 3.11 or newer.

```bash
git clone https://github.com/aryavdas009-ctrl/microplastic-neuroinflammation-ml.git
cd microplastic-neuroinflammation-ml
pip install -r requirements.txt

# demonstration dataset
python code/build_dataset.py --mode simulate --out data/arms.csv
python code/run_analysis.py

# real extracted dataset
python code/build_dataset.py --mode real --out data/arms.csv
python code/run_analysis.py
```

`run_analysis.py` writes every figure to `figures/` and every result table to `results/`. All random seeds are fixed at 21, so runs are byte-identical on the same library versions.

## Data

`demo_dataset.csv` is the **validation benchmark**: 640 arms generated from a fixed, documented generative mechanism (see Table 1 of the manuscript) in which surface charge, particle size, and additive load drive the outcome and polymer identity contributes almost nothing beyond its descriptors. It exists so the pipeline can be shown to recover a known structure before being trusted to report the absence of one. Results from it are validation results, not biological findings.

`extracted_arms.csv` holds the pilot extraction from published primary studies (10 arms, 2 studies), each row carrying a DOI and an extraction-confidence flag. `evidence_map.md` holds verified aggregate findings from two systematic reviews. Together these support the evidence-gap analysis in the manuscript.

To extend the extraction, populate `data/extraction_template.csv`, save it as `extracted_arms.csv`, and run in `--mode real`.

## Citation

If you use this code or data, please cite the manuscript and this repository.

## License

Code is released under the MIT License (see `LICENSE`). The extracted dataset, once published, is released under CC BY 4.0.
