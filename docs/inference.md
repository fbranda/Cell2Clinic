# Optional original inference

Original runs used Python 3.13.5 and the separate Mac environments recorded in `protocol/*_provenance.json` (CPU PyTorch 2.16.0 and MPS PyTorch 2.12.0). These are historical versions; use the exact compatible environment and model terms. The downstream `requirements.txt` is not an inference environment lock.

The following assumes access to original raw H5AD snapshots and original manifests from the private archives. Do not change the seed, revision, anchors, gene symbol column, minimum or maximum cells per type to recreate the recorded run.

```bash
REV=a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56
python inference/cell2clinic.py run /path/stephenson_covid19.h5ad /path/manifest_pilot38.csv \
  --donor-col donor_id --sample-col sample_id --celltype-col initial_clustering \
  --gene-col feature_name --canonical-col 1 --counts raw --device cpu --batch-size 2 \
  --revision "$REV" --config protocol/pilot38_config.json --out results/stephenson
python inference/cell2clinic_checkpoint.py run /path/combat2022.h5ad /path/combat_manifest_final.csv \
  --donor-col donor_id --sample-col scRNASeq_sample_ID --celltype-col cell_type \
  --gene-col feature_name --canonical-col 1 --counts raw --device mps --batch-size 2 \
  --revision "$REV" --config protocol/combat_config.json --out results/combat
```

Use the same command with `--resume` only for an interrupted compatible checkpoint run. Do not disable MPS memory safety limits. The CPU/MPS benchmark was limited to 12 cells. The model encoder was not rerun by the release verification workflow.

Pseudobulk: consult each exporter `--help`; use the original matching donor metadata and inference output. Semantic: see `semantic/README.md` (paths adapt to this repository). Raw snapshot versions, original clinical eligibility and prompt review require independent author validation. `crosscohort_analysis.py` is a historical diagnostic script that prints pseudonymous records; run only locally in a private environment, with `pilot38_metadata.csv` present. Its outputs are not intended for public CI.
