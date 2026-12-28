# JOSS Manuscript Draft (`paper.md` / `paper.bib`)

This directory contains the JOSS-formatted manuscript draft for `xfoil-turbo`.

## Pre-Submission Eligibility & Checklist

Per the [JOSS Pre-Review Screening Criteria](https://joss.readthedocs.io/en/latest/submitting.html#pre-review-screening-criteria):

1. **Public Open-Source History (Required before JOSS submission):**
   - Software initially developed privately must be **publicly available for more than six months**, with ongoing public commits/releases/issues or PRs and documented evidence of actual scientific research usage before submitting to JOSS.
   - At initial public release (`v1.0.0`), publish a GitHub Release archived on **Zenodo** (DOI registers upon record publication) and submit the companion technical report to **arXiv** (`arxiv/`). Keep this JOSS manuscript updated and submit to JOSS once the >6-month public history and research-usage criteria are met.
2. **Human Author Confirmation Required:**
   - Replace the placeholder `authors`, `orcid`, and `affiliations` fields in `paper.md` with verified human author details (include Beihang University only for an affiliated co-author who has explicitly approved the manuscript).
   - Complete and sign off the human oversight statement in the **AI Usage Disclosure** section after human authors have personally reviewed and verified all code, figures, citations, and prose.
3. **Local JOSS PDF Preview (requires Docker):**
   ```bash
   docker run --rm --volume "$PWD/paper:/data" --user $(id -u):$(id -g) --env JOURNAL=joss openjournals/inara
   ```
