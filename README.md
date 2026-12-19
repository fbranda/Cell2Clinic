# Cell2Clinic

Research software for evaluating molecular-to-clinical embedding alignment, supervised cross-cohort recoverability and comparative discrimination. **Not clinical decision support.** This is a private-release candidate; it is not a published paper or a certified clinical model.

## Quick start: reproduce existing analyses

Python 3.13.5 was used for the downstream runs. Install the pinned analysis dependencies (no model or GPU required):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/reproduce.py --inputs /absolute/path/to/archives \
  --gmt /absolute/path/to/h.all.v2025.1.Hs.symbols.txt --out reproduced
```

`tools/reproduce.py` validates input SHA-256 digests, runs the benchmark and sensitivity scripts, regenerates Figures 1–8, and compares aggregate numerical outputs to the archived results within tolerance. The original source archives are not distributed here. The local end-to-end rerun passed the ten checks recorded in `expected/reproduction_verification.json`; all six synthetic unit tests passed. GitHub-hosted CI has not yet been executed. Expected files in the input directory:

- `Cell2Clinic_pilot38_results.zip`
- `Cell2Clinic_COMBAT_results.zip`
- `Cell2Clinic_pseudobulk_results.zip`
- `Cell2Clinic_COMBAT_pseudobulk.zip`
- `Cell2Clinic_semantic_results.zip`

The independently obtained MSigDB Hallmark release 2025.1.Hs must match the original file checksum (see `expected/biology/audit.json`). A text extension rather than GMT is acceptable; content must match. See `docs/data_access.md` and `docs/inference.md`.

## Layout

- `inference/`: original cell serialization, encoder, checkpoint, Stephenson selection, pseudobulk export scripts.
- `semantic/`: fixed prompt bank, semantic and dimensionality analysis.
- `Cell2Clinic_final_benchmark/`: donor-level pooled/cell-type expression and embedding comparisons.
- `audit_extension.py`: exploratory block scaling, timing, residualization and site-conditional sensitivity.
- `make_figures.py`: Figures 1–7 and derived tables.
- `biology/`: donor-level log-CPM regression, Hallmark gene-set scoring and partial correlation; Figure 8.
- `protocol/`: frozen encoder revision, configs, plan, source archive hashes and recorded provenance.
- `expected/`: aggregate reference results for numerical comparisons; not raw individual-level predictions.
- `tests/`: synthetic unit tests, unrelated to clinical performance; CI runs these tests only.
- `tools/reproduce.py`: local reproduction entry point; no cloud access or credential prompts.

## Interpretation and limitations

The primary score is fixed severe-minus-mild cosine similarity and is not reversed for reporting. Both cohorts exhibit an unintended direction of discrimination. A source-trained logistic probe transfers across cohorts; no test labels are used for fitting, but reverse transfer and several baseline and biological analyses are exploratory. Strong raw-expression baselines are competitive. Conditional bootstrap intervals do not include fitting uncertainty. Distinct study IDs do not prove participant independence; inclusion in encoder pretraining is unknown. The two clinical severity definitions are related, not identical. Hallmark scores are not GSEA NES, and pooled effects can reflect composition. No mechanism, general superiority, prospective utility, or model-held-out evaluation is claimed.

## Before public release

Review dataset and model licenses, third-party terms, prompt and cell-type clinical validity, AI-use disclosure, contributor approval, and consent/ethics. Do not upload archives, counts, embeddings, sample IDs, clinical metadata, per-donor outputs or the MSigDB gene sets unless permitted. The repository excludes these inputs and outputs by default; `.gitignore` is not a substitute for reviewing tracked files. A license and formal citation must be approved by the authors/institution. See `docs/release_checklist.md`. No repository URL or DOI has been minted yet.
