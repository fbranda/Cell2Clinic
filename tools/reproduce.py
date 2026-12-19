"""Reproduce downstream analyses from authorized local archives; no network access."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
INPUTS=['Cell2Clinic_pilot38_results.zip','Cell2Clinic_COMBAT_results.zip','Cell2Clinic_pseudobulk_results.zip','Cell2Clinic_COMBAT_pseudobulk.zip','Cell2Clinic_semantic_results.zip']
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def compare(a,b):
    a,b=pd.read_csv(a),pd.read_csv(b)
    if list(a.columns)!=list(b.columns) or a.shape!=b.shape: raise ValueError('Table shape/schema mismatch')
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]):
            np.testing.assert_allclose(a[c],b[c],atol=1e-8,rtol=1e-8,equal_nan=True,err_msg=c)
        else: pd.testing.assert_series_equal(a[c],b[c],check_dtype=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--gmt',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('reproduced'));a=p.parse_args()
    inp=a.inputs.resolve();out=a.out.resolve();gmt=a.gmt.resolve();out.mkdir(parents=True,exist_ok=True)
    hashes=json.loads((ROOT/'protocol/input_sha256.json').read_text())
    for name in INPUTS:
        if digest(inp/name)!=hashes[name]:raise ValueError(f'Input checksum mismatch: {name}')
    bio=json.loads((ROOT/'expected/biology/audit.json').read_text())
    if digest(gmt)!=bio['gmt']['sha256']:raise ValueError('Hallmark file checksum mismatch; use the exact original release file')
    def run(script,*args):subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],check=True,cwd=ROOT)
    run('Cell2Clinic_final_benchmark/benchmark.py','--root',inp,'--out',out/'benchmark')
    run('audit_extension.py','--root',inp,'--out',out/'benchmark')
    run('make_figures.py','--root',inp,'--out',out/'figures','--results',out/'benchmark')
    run('biology/figure8.py','--root',inp,'--out',out/'biology','--gmt',gmt)
    checks=[]
    for n in ['metrics.csv','paired_differences.csv','extended_metrics.csv','extended_deltas.csv','timing_sensitivity.csv','prompt_contrast_metrics.csv','compression_transfer.csv']:
        compare(out/'benchmark'/n,ROOT/'expected'/n);checks.append(n)
    for n in ['site_permutation.json']:
        x,y=[json.loads(p.read_text()) for p in (out/'benchmark'/n,ROOT/'expected'/n)]
        if x!=y:raise ValueError(f'JSON mismatch: {n}')
        checks.append(n)
    got=json.loads((out/'biology/audit.json').read_text())
    for mode in ['full','matched']:
        for k,v in bio['results'][mode].items(): np.testing.assert_allclose(got['results'][mode][k],v,atol=1e-8)
    for mode in ['full','matched']:
        pth=pd.read_csv(out/'biology'/f'{mode}_pathway_effects.csv');ass=pd.read_csv(out/'biology'/f'{mode}_pathway_embedding_associations.csv')
        want=json.loads((ROOT/'expected/biology/pathway_summary.json').read_text())[mode]
        observed={'tested_pathways':len(pth),'same_direction':int(pth.same_direction.sum()),'replication_q_lt_005':int((pth.replication_q<.05).sum()),'embedding_association_tests':len(ass),'embedding_association_q_lt_005':int((ass.q<.05).sum()),'min_association_q':float(ass.q.min()),'t_stat_spearman':float(pth.Stephenson_t.corr(pth.COMBAT_t,method='spearman'))}
        for k,v in observed.items():np.testing.assert_allclose(v,want[k],atol=1e-8)
    checks+=['biology gene-level audit','biology pathway summary']
    report={'passed':checks,'input_sha256':{k:hashes[k] for k in INPUTS},'gmt_sha256':digest(gmt),'note':'Downstream numerical reproduction only; no new model inference or independent clinical validation.'}
    (out/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
