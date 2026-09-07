# Submission guide

Everything in this package, what to do with it, and what is still outstanding.

## Files

| File | Purpose |
|---|---|
| `explainable_ml_microplastic_neuroinflammation.docx` | The manuscript. This is what you submit. |
| `explainable_ml_microplastic_neuroinflammation.pdf` | Read-only version for review and sharing |
| `repo/` and `repo.zip` | The GitHub repository: code, data, figures, results |
| `repo/paper/manuscript.md` | Editable Markdown source of the paper |
| `repo/data/extracted_arms.csv` | Real extracted arms so far (10 arms, 2 studies) |
| `repo/data/evidence_map.md` | Verified aggregate findings from two systematic reviews |
| `repo/SOURCES.md` | Which databases are reachable, and the two extraction leads |

## Placeholders to fill before submitting

1. `[DOI]` in Code availability — your Zenodo DOI (see below). This is the only
   placeholder left; the GitHub URL and `CITATION.cff` are already filled in.

Most journals ask about generative-AI use on the submission form rather than in the
manuscript. Answer that question directly when it appears.

## Putting the repository on GitHub

Create an empty public repo at github.com/new (no README, since one exists), then
from inside the unzipped folder:

```bash
git init
git add .
git commit -m "Analysis pipeline, dataset, and manuscript"
git branch -M main
git remote add origin https://github.com/aryavdas009-ctrl/microplastic-neuroinflammation-ml.git
git push -u origin main
```

## Getting a DOI

Journals want a permanent archive, not just a GitHub link, because repositories can
be deleted. Log in to Zenodo with your GitHub account, switch this repository on in
the Zenodo GitHub settings, then create a Release on GitHub. Zenodo mints a DOI
automatically. That DOI goes in the Code availability statement.

## What the paper claims, and what it does not

The manuscript is a two-part study: a pipeline validated against a benchmark with a
documented generative mechanism, and an evidence-gap analysis of whether the published
literature can supply the data that pipeline needs. Part 1 results are validation
results and the paper says so throughout; no biological claim is drawn from them.
Part 2 is built on two systematic reviews and a ten-arm pilot extraction, both real.

There is nothing left standing in for anything, so the paper is complete as written.

## Extending it

The natural follow-on is to run the validated pipeline on real extracted data. To do that:

1. Open the Vojnits et al. 2025 article page (doi 10.1186/s12989-025-00647-4) in a
   browser and download **Supplementary Table 1**, the Excel list of all 234
   neurotoxicity studies. That file is the screening set.
2. Screen it against the inclusion criteria in Appendix 1 of the manuscript.
3. Extract one row per exposure arm into `data/extracted_arms.csv`, following the ten
   rows already there as the format template.
4. Settle two coding issues the pilot surfaced: the two-marker outcome rule currently
   excludes oxidative-stress markers, which caused a clearly positive in vivo arm to
   code as 0; and per-dose significance usually sits in a figure panel rather than the
   text, so rows need the `extraction_confidence` flag.
5. Run `python code/build_dataset.py --mode real --out data/arms.csv` then
   `python code/run_analysis.py`.

Expect roughly 60 to 150 arms, most of them polystyrene. The evidence-gap analysis
already predicts that the polymer-identity ablation will not be estimable at that
composition, which is itself the paper's finding.

## Where to submit

The paper is written in the format of student research journals such as the Journal
of Emerging Investigators, the Journal of Student Research, and Curieux. Check each
journal's word limits and reference style before submitting, since the current draft
runs about 5,600 words with 37 references, 12 figures, and 8 tables, which is long for some of
them. Figures are supplied at 150 dpi in `repo/figures/` if a journal asks for
separate figure files.
