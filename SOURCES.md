# Source access notes

## Blocked to automated retrieval
- PubMed (`pubmed.ncbi.nlm.nih.gov`) — reCAPTCHA
- PubMed Central (`pmc.ncbi.nlm.nih.gov`) — reCAPTCHA
- NCBI E-utilities API (`eutils.ncbi.nlm.nih.gov`) — blocked
- MDPI (`mdpi.com`) — 403 on direct article URLs
- ResearchGate — login wall

These are all reachable from a normal browser. A human can open them; a script cannot.

## Reachable in full text
- Frontiers (`frontiersin.org/.../full`) — confirmed, full methods and results
- bioRxiv (`biorxiv.org/content/.../full`) — confirmed, preprints
- BMC / Springer Open (`link.springer.com`, BMC journals) — open-access articles
- Semantic Scholar PDF mirror (`pdfs.semanticscholar.org`) — often mirrors MDPI and
  other publishers that block direct access
- ScienceDirect — abstracts and some open-access full texts
- PLOS, eLife, Nature Communications — open access
- DOAJ, OpenAlex, CORE, Crossref — metadata and open-access locations

Practical rule: when a paper is blocked at the publisher, search for its DOI plus
`pdfs.semanticscholar.org` or check bioRxiv for a preprint version.

## High-value extraction leads (not yet mined)

These two reviews already contain per-study extraction tables. Mining them is far
faster than reading primary papers one at a time, though every row taken from a
review must be verified against the primary source before it enters the dataset.

1. **Chulkov et al. 2025**, *Int J Mol Sci* 26:11194, doi 10.3390/ijms262211194.
   Table 3: "Experimental studies on neurodegenerative toxicity of microplastics and
   nanoplastics: models, particle types, concentrations, and key effects"
   (n = 26 primary sources), plus Supplementary Table S4.
   MDPI blocks direct access; mirror available at
   https://pdfs.semanticscholar.org/4f2c/9cf249fe7343fc20f8112e58fb9f122993d5.pdf

2. **Vojnits et al. 2025**, *Particle and Fibre Toxicology*, doi 10.1186/s12989-025-00647-4.
   "A systematic review of the potential neurotoxicity of micro- and nanoplastics:
   the known and unknown." Synthesises **234 original research articles** across
   aquatic, terrestrial, and in vitro models, with supplementary material.
   BMC, open access.

Between them these cover most of the primary literature this project needs, and
their reference lists define the screening set.
