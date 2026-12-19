# Cell2Clinic: cross-cohort pseudobulk benchmark
Run from a directory containing the four original ZIP archives, e.g.
python benchmark.py --root /path/to/archives --out /path/to/results

Inputs: Cell2Clinic_pseudobulk_results.zip, Cell2Clinic_pilot38_results.zip,
Cell2Clinic_COMBAT_pseudobulk.zip, Cell2Clinic_COMBAT_results.zip.
Outputs: metrics.csv, paired_differences.csv, predictions.csv, audit.json,
common_genes.csv. No foundation model inference needed.

Unit of analysis: donor. Pooled pseudobulk uses all selected cells in each
sample, restricted to the intersection of exact Ensembl IDs. CPM calculated
over the common gene universe. Cell-type models use ten approximate common
categories, excluding unmapped types; embeddings are optionally recomputed
from these same types. Full composition uses proportions of the harmonized
types, whereas matched presence uses binary detection (the capped matched
sample is not representative of cell proportions).

Each direction: training cohort only fits gene detection filter (CPM >=1
in >=20% of training donors), variable-gene selection (1,000 pooled; 200
per type), PCA (10 PCs), imputation, feature standardization, L2 logistic
regression C=0.1. Cell-type missing blocks imputed using training means.
Direct pooled HVG and all-detected gene logistic baselines are additional
exploratory sensitivity analyses introduced after the initial PCA benchmark;
no test labels are used to fit any model. The number of features in each
block differs, so unweighted concatenation with fixed L2 does not constitute
a definitive test of incremental information. Age uses exact or approximate
decade midpoints, >=91 set to 95; symptom duration median-imputed on training.
Clinical variables measured at sampling, not a prospective prediction task.

AUPRC denotes average precision. AUROC intervals and paired differences:
10,000 bootstrap resamples of fixed test predictions within site and label,
shared resampling weights across methods. Conditional on the fitted models;
does not quantify training uncertainty. Overall AUROC compares all pairs;
stratified AUROC compares within-site pairs only, weighted by number of
case/control pairs. For COMBAT (Oxford only) these coincide. Intervals are
nominal and unadjusted for multiplicity; exploratory comparisons not claims
of statistically established superiority, equivalence or noninferiority.

Prior analyses observed the CCAS reversal in Stephenson and confirmed its
direction in COMBAT. The primary score remains unchanged; no inverted
score is claimed as a successful original zero-shot classifier.
Potential shared donors, pretraining exposure, clinical timing differences,
and imperfect cell annotation harmonization remain limitations. The reverse
direction is a reciprocal exploratory transfer, not a new independent
prospective test. No clinical deployment claims.

Environment recorded in audit.json.
