# Cell2Clinic v0.2 — Semantic robustness and representation compression

Research only. Exploratory analysis of the Stephenson pilot (38 patients, 5,370 cells). The original zero-shot CCAS remains unchanged. This extension was designed after observing the pilot, so it cannot be treated as confirmatory. No new cellular inference is required.

## Contents
- `prompts.csv`: 100 proposed English phenotype descriptions, requiring independent clinical review before external validation. Twenty-five matched pairs (15 clinical, 5 physiology, 5 respiratory support); 10 each of critical, immunology, molecular, healthy and unrelated descriptions. Critical and other single-anchor categories are exploratory, not binary outcome labels. Healthy descriptions are not validated against healthy donors in this cohort.
- `semantic_benchmark.py`: checks patient/cell ordering and score reproduction, computes dimensionality sensitivity, site-stratified metrics, paired conditional bootstrap, and leave-one-site-out L2 logistic regression (C=0.1). Reuses the original model revision, text-only configuration, float32 and 6,400-token limit. Checks the original four anchor vectors before embedding new text with empty prefix and the registered SearchQuery prefix. Each mode is reported separately. Does not select a best prompt or reverse the original score.
- `compression_verified/`: actual results computed from the uploaded pilot arrays and metadata. The 2,000 bootstrap resamples are conditional on site and severity counts, so the 768d interval differs from the original within-class bootstrap. The `patient_first` strategy truncates and renormalizes stored patient and anchor vectors; `cell_first` truncates and normalizes cells before reaggregating and uses the same truncated stored anchor centroids. These are storage/composition sensitivity analyses, not clinical noninferiority tests. The centered effective rank is descriptive, bounded by n-1 (37).
- `make_prompts.py`: reproducible generator for the prompt list.

## Run on your Mac
Extract the archive into the existing Cell2Clinic project (so that the `Cell2Clinic_semantic_v02` folder is inside it). Keep the original result directory and metadata CSV in place. From the project root with the existing virtual environment active:

```bash
cd ~/Downloads/Cell2Clinic
source .venv/bin/activate
PILOT=results/stephenson_pilot38_20261218_094719
SEMOUT="results/stephenson_semantic_$(date +%Y%m%d_%H%M%S)"
python Cell2Clinic_semantic_v02/semantic_benchmark.py \
  --pilot "$PILOT" \
  --metadata results/stephenson_preflight/pilot38_metadata.csv \
  --device cpu --batch-size 8 \
  --out "$SEMOUT"
```

If the folder name is different, replace `PILOT` with the actual directory. The script will compute compression and then encode 206 short strings (six original anchor members and 100 new descriptions in each of two prompt modes). No H5AD or new cell embeddings are needed. The model-loading path requires the existing Hugging Face environment and cached model. CPU is chosen to match the previous run. Do not interpret SearchQuery as an officially validated cell-to-clinic task prefix; it is a sensitivity analysis.

Package results after successful completion:

```bash
zip -r "$HOME/Downloads/Cell2Clinic_semantic_results.zip" "$SEMOUT" Cell2Clinic_semantic_v02/prompts.csv
```

## Verification and limitations
Actual compression analysis completed successfully on the supplied data; full patient aggregation and original score were checked against the archive. The downstream benchmark was also exercised with synthetic text vectors solely to test output generation (no synthetic results retained). Actual new text inference was not executed in this environment. Original gene serialization reproduces the model-card example; a full audit of raw count provenance, canonical mapping, per-cell token lengths/truncation and possible pretraining overlap remains necessary. The prompt bank is not clinically expert-validated, and results across pairs are dependent, not independent hypothesis tests. No causal inference or clinical deployment claims.

Model card: https://huggingface.co/google/embeddinggemma-biomed
