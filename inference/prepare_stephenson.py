"""Prepare outcome-blind-to-embeddings manifests for the Cell2Clinic v0.1 pilot."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

LABELS = {'Ward_noO2': 0, 'Ward_NIV': 1, 'ITU_NIV': 1, 'ITU_intubated': 1}
SEED = 20261218

def select_samples(obs):
    cols = ['donor_id', 'sample_id', 'Status', 'Collection_Day', 'Resample', 'Status_on_day_collection', 'Site', 'initial_clustering', 'sex']
    x = obs[cols].copy()
    for c in cols:
        x[c] = x[c].astype('string').str.strip()
    x = x[(x.Status == 'Covid') & (x.Collection_Day == 'D0') & (x.Resample == 'Initial')].copy()
    if x.empty:
        raise ValueError('No baseline COVID cells')
    for c in ['donor_id','sample_id']:
        if x[c].isna().any() or x[c].isin(['','nan','unknown','None']).any():
            raise ValueError('Missing or ambiguous IDs: '+c)
    if x.groupby('sample_id').donor_id.nunique().gt(1).any():
        raise ValueError('A sample ID maps to multiple donors')
    records=[]
    for (donor,sample), g in x.groupby(['donor_id','sample_id'],sort=True):
        r={'donor_id':str(donor),'sample_id':str(sample),'n_cells':len(g)}
        for c in ['Status_on_day_collection','Site','sex']:
            vals=g[c].fillna('<missing>').unique()
            r[c]=str(vals[0]) if len(vals)==1 else '<conflicting>'
        r['n_eligible_types']=int(g.initial_clustering.value_counts().ge(10).sum())
        records.append(r)
    audit=pd.DataFrame(records)
    audit['severe']=audit.Status_on_day_collection.map(LABELS).astype('Int64')
    audit['decision']='not_selected'
    for _,g in audit.groupby('donor_id',sort=True):
        # Avoid ambiguous baseline phenotypes/centres. Different detailed labels
        # within the same binary category are allowed.
        if g.severe.isna().any() or g.severe.nunique()!=1 or g.Site.nunique()!=1 or g.Site.isin(['<missing>','<conflicting>','']).any():
            audit.loc[g.index,'decision']='excluded_ineligible_or_conflicting_baseline'
            continue
        eligible=g[g.n_eligible_types>0].sort_values(['n_cells','sample_id'],ascending=[False,True])
        if eligible.empty:
            audit.loc[g.index,'decision']='excluded_no_eligible_cell_type'
            continue
        audit.loc[eligible.index[0],'decision']='selected'
    chosen=audit[audit.decision=='selected'].copy().sort_values('donor_id')
    if set(chosen.severe)!={0,1}:
        raise ValueError('Both outcome classes required; review sample metadata')
    return audit, chosen

def check_raw(a):
    if a.raw is None or 'feature_name' not in a.raw.var:
        raise ValueError('raw.X or raw.var.feature_name missing; do not substitute normalized X')
    m=a.raw.X
    rng=np.random.default_rng(SEED)
    ix=np.sort(rng.choice(a.n_obs,min(100,a.n_obs),replace=False))
    block=m[ix,:]
    vals=block.data if sparse.issparse(block) else np.asarray(block).ravel()
    if not len(vals) or not np.isfinite(vals).all() or np.any(vals<0) or not np.allclose(vals,np.round(vals),atol=1e-6,rtol=0) or not np.any(vals>0):
        raise ValueError('Sampled raw.X values failed integer count sanity check')
    genes=a.raw.var.feature_name.astype(str)
    return {'raw_shape':list(m.shape),'raw_feature_name_available':True,'raw_unique_feature_names':int(genes.nunique()),'raw_sampled_rows':len(ix),'raw_integer_check':'passed on sampled rows only; not proof of provenance'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('h5ad'); p.add_argument('--out',default='results/stephenson_preflight'); p.add_argument('--config',default='config/pilot.json'); args=p.parse_args()
    import anndata as ad
    out=Path(args.out)
    if out.exists(): raise FileExistsError(str(out)+' already exists; choose a fresh output directory')
    a=ad.read_h5ad(args.h5ad,backed='r')
    try:
        raw=check_raw(a)
        audit,chosen=select_samples(a.obs)
    finally:
        a.file.close()
    cols=['donor_id','sample_id','severe']
    full=chosen[cols].copy()
    rng=np.random.default_rng(SEED)
    smoke=pd.concat([g.iloc[np.sort(rng.choice(len(g),min(2,len(g)),replace=False))] for _,g in full.groupby('severe',sort=True)]).sort_values('donor_id')
    cfg=json.loads(Path(args.config).read_text()); cfg['max_cells_per_type']=2
    counts=pd.crosstab(chosen.Site,chosen.severe).reindex(columns=[0,1],fill_value=0)
    summary={**raw,'baseline_samples':len(audit),'baseline_donors':int(audit.donor_id.nunique()),'eligible_donors':len(full),'mild':int((full.severe==0).sum()),'severe':int((full.severe==1).sum()),'donor_counts_by_site':{str(k):{'mild':int(v[0]),'severe':int(v[1])} for k,v in counts.iterrows()},'sample_decisions':{str(k):int(v) for k,v in audit.decision.value_counts().items()},'smoke_donors':len(smoke),'smoke_max_cells_per_type':2}
    out.mkdir(parents=True,exist_ok=False)
    audit.to_csv(out/'sample_audit.csv',index=False); chosen.to_csv(out/'eligible_sample_metadata.csv',index=False)
    full.to_csv(out/'manifest.csv',index=False); smoke.to_csv(out/'manifest_smoke.csv',index=False)
    (out/'smoke_config.json').write_text(json.dumps(cfg,indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
