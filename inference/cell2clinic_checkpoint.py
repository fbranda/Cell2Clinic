"""Research-only Cell2Clinic pilot. No clinical decision support."""
import argparse, json, hashlib, platform, os, importlib.metadata as md
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score, average_precision_score

MODEL = 'google/embeddinggemma-biomed'
SEED = 20261218

def unit(x):
    x=np.asarray(x,dtype=np.float32)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n<=1e-12):
        raise ValueError('Nonfinite or zero vector')
    return x/n

def serialize(counts, genes, canonical):
    # Input is a single raw UMI vector; collapse duplicate canonical symbols.
    x=np.asarray(counts).ravel().astype(float)
    if len(x)!=len(genes) or not np.isfinite(x).all() or (x<0).any() or not np.allclose(x,np.round(x),atol=1e-6,rtol=0):
        raise ValueError('Expected nonnegative integer raw counts, aligned to gene symbols')
    d={}
    for g,v in zip(genes,x):
        if g in canonical and v>0: d[g]=d.get(g,0)+v
    if not d: raise ValueError('No expressed canonical genes')
    total=sum(d.values())
    vals={g:np.log1p(v*10000/total) for g,v in d.items()}
    hist=np.bincount([min(15,int(v/0.5)) for v in vals.values()],minlength=16)
    bins=' '.join(f'{i*.5:.1f}:{n}' for i,n in enumerate(hist) if n)
    ranks=sorted(vals,key=lambda g:-vals[g])[:2048]
    tiers={}
    for g in ranks: tiers.setdefault(f'{vals[g]:.2f}',[]).append(g)
    body='; '.join(f'{v}: '+', '.join(gs) for v,gs in tiers.items())
    return f'Expressed genes: {len(vals)}. Expression histogram (log1p, bin=0.5): {bins}. Genes: {body}'

def aggregate(z, meta):
    # Equal weight among observed cell types; primary sample-level representation.
    z=unit(z); meta=meta.reset_index(drop=True)
    if len(z)!=len(meta): raise ValueError('Embedding/metadata mismatch')
    patients=[]; vectors=[]; compositions=[]
    for donor, df in meta.groupby('donor_id',sort=True):
        if df.sample_id.nunique()!=1 or df.severe.nunique()!=1: raise ValueError('One preselected sample and label per donor required')
        groups=df.groupby('cell_type',sort=True).indices
        local=z[df.index.to_numpy()]
        # Do not normalize individual centroids: preserve within-type coherence.
        means=[local[idx].mean(axis=0) for idx in groups.values()]
        vectors.append(unit(np.mean(means,axis=0)))
        patients.append({'donor_id':donor,'sample_id':df.sample_id.iloc[0],'severe':int(df.severe.iloc[0]),'n_cells':len(df),'n_cell_types':len(groups)})
        compositions.append({k:len(idx)/len(df) for k,idx in groups.items()})
    return pd.DataFrame(patients),np.stack(vectors),pd.DataFrame(compositions).fillna(0)

def evaluate(y,s,seed=SEED,n_boot=2000,n_perm=2000):
    y=np.asarray(y,dtype=int); s=np.asarray(s,dtype=float)
    if set(y)!={0,1} or not np.isfinite(s).all(): raise ValueError('Both outcome classes and finite scores required')
    auc=roc_auc_score(y,s); ap=average_precision_score(y,s)
    rng=np.random.default_rng(seed); ix=[np.where(y==k)[0] for k in (0,1)]
    boot=[]
    for _ in range(n_boot):
        j=np.concatenate([rng.choice(i,len(i),replace=True) for i in ix]); boot.append([roc_auc_score(y[j],s[j]),average_precision_score(y[j],s[j])])
    p=(1+sum(roc_auc_score(rng.permutation(y),s)>=auc for _ in range(n_perm)))/(n_perm+1)
    ci=np.quantile(boot,[.025,.975],axis=0)
    return dict(n=int(len(y)),n_severe=int(y.sum()),auroc=float(auc),auroc_ci95=ci[:,0].tolist(),auprc=float(ap),auprc_ci95=ci[:,1].tolist(),prevalence=float(y.mean()),permutation_p_one_sided=float(p))

def inspect(args):
    import anndata as ad
    a=ad.read_h5ad(args.h5ad,backed='r')
    print('Shape:',a.shape,'layers:',list(a.layers.keys()),'raw:',a.raw is not None)
    print('var columns:',list(a.var.columns)); print(a.var.head().to_string())
    print('obs columns:',list(a.obs.columns))
    for col in a.obs.columns:
        if a.obs[col].nunique(dropna=False)<=30: print(col,a.obs[col].value_counts(dropna=False).to_dict())
    a.file.close()

def atomic_write(path, writer):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        writer(f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def checkpoint_setup(out, signature, obs, resume):
    cp=out/'checkpoints'; state=out/'checkpoint_state.json'
    if resume:
        if not state.exists(): raise ValueError('No valid checkpoint state; use a new output directory')
        if json.loads(state.read_text())!=signature: raise ValueError('Checkpoint inputs or environment differ; use a new output directory')
        if not cp.is_dir(): raise ValueError('Checkpoint directory missing')
        if (out/'sampled_cells.csv').read_bytes()!=obs.to_csv(index=False).encode(): raise ValueError('Checkpoint cell selection differs')
    else:
        cp.mkdir(exist_ok=False)
        atomic_write(out/'sampled_cells.csv',lambda f:f.write(obs.to_csv(index=False).encode()))
        atomic_write(state,lambda f:f.write(json.dumps(signature,sort_keys=True,indent=2).encode()))
    return cp

def checkpoint_batch(cp, start, n, encode):
    dest=cp/f'{start:08d}.npy'
    if dest.exists():
        v=np.load(dest,allow_pickle=False)
        if v.shape!=(n,768) or not np.isfinite(v).all() or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4):
            raise ValueError(f'Invalid checkpoint: {dest}')
        return v,True
    v=np.asarray(encode(),dtype=np.float32)
    if v.shape!=(n,768) or not np.isfinite(v).all() or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4):
        raise ValueError('Unexpected embedding shape or values')
    atomic_write(dest,lambda f:np.save(f,v,allow_pickle=False))
    return v,False

def run(args):
    import anndata as ad
    import torch
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import hf_hub_download, HfApi
    out=Path(args.out)
    if args.batch_size<1: raise ValueError('Positive batch size required')
    if args.resume:
        if not out.is_dir(): raise ValueError('Resume directory does not exist')
    else: out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path(args.config).read_text()); rng=np.random.default_rng(cfg['seed'])
    a=ad.read_h5ad(args.h5ad,backed='r')
    manifest=pd.read_csv(args.manifest,dtype=str,keep_default_na=False)
    required=['donor_id','sample_id','severe']
    if not set(required)<=set(manifest) or manifest.empty or manifest.donor_id.duplicated().any() or manifest.sample_id.duplicated().any() or not set(manifest.severe)<={'0','1'} or any((manifest[c].str.strip()=='').any() for c in required): raise ValueError('Manifest must have one unique sample per donor and binary severity')
    if set(manifest.severe)!={'0','1'}: raise ValueError('Both severity classes required')
    manifest['severe']=manifest.severe.astype(int)
    obs=a.obs[[args.donor_col,args.sample_col,args.celltype_col]].copy(); obs.columns=['donor_id','sample_id','cell_type']
    obs['row']=np.arange(len(obs)); obs=obs.dropna(); obs[['donor_id','sample_id','cell_type']]=obs[['donor_id','sample_id','cell_type']].astype(str)
    obs=obs.merge(manifest[required],on=['donor_id','sample_id'],how='inner',validate='many_to_one')
    obs=obs[obs.cell_type.str.strip()!='']
    selections=[]
    for _,df in obs.groupby(['donor_id','cell_type'],sort=True):
        if len(df)>=cfg['min_cells_per_type']:
            selections.append(df.iloc[np.sort(rng.choice(len(df),min(len(df),cfg['max_cells_per_type']),replace=False))])
    if not selections: raise ValueError('No eligible cells')
    obs=pd.concat(selections).sort_values('row').reset_index(drop=True)
    if set(obs.donor_id)!=set(manifest.donor_id): raise ValueError('Some manifest donors lack eligible cells; review audit before analysis')
    if args.counts=='raw':
        if a.raw is None: raise ValueError('raw not available')
        matrix=a.raw.X; var=a.raw.var
    elif args.counts=='X': matrix=a.X; var=a.var
    else: matrix=a.layers[args.counts]; var=a.var
    genes=var.index.astype(str).to_numpy() if args.gene_col=='index' else var[args.gene_col].astype(str).to_numpy()
    revision=HfApi().model_info(MODEL,revision=args.revision).sha
    path=hf_hub_download(MODEL,'canonical_genes.tsv',revision=revision)
    tab=pd.read_csv(path,sep='\t',header=None,dtype=str,keep_default_na=False)
    # Require explicit column if vocabulary is not a one-column symbol list.
    if args.canonical_col is None and tab.shape[1]!=1: raise ValueError('Inspect canonical_genes.tsv and pass --canonical-col (zero-based)')
    canon=set(tab.iloc[:,args.canonical_col or 0]); canon.discard('gene_symbol'); canon.discard('symbol'); canon.discard('')
    if not 17000<=len(canon)<=19000 or not {'CD3E','CD74','MS4A1'}<=canon: raise ValueError('Canonical gene list not recognized')
    if len(set(genes)&canon)<5000: raise ValueError('Too few mapped canonical symbols; check gene column and full raw matrix')
    dataset=Path(args.h5ad).resolve(); st=dataset.stat()
    signature={'model':MODEL,'revision':revision,'dataset':str(dataset),'dataset_size':st.st_size,'dataset_mtime_ns':st.st_mtime_ns,
               'manifest_sha256':hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
               'config_sha256':hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
               'canonical_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
               'selection_sha256':hashlib.sha256(obs.to_csv(index=False).encode()).hexdigest(),
               'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'arguments':{k:v for k,v in vars(args).items() if k not in ('func','resume','out')},
               'python':platform.python_version(),'platform':platform.platform(),
               'packages':{k:md.version(k) for k in ['torch','sentence-transformers','transformers','anndata','numpy','scipy','scikit-learn','huggingface-hub']}}
    cp=checkpoint_setup(out,signature,obs,args.resume)
    model=SentenceTransformer(MODEL,revision=revision,device=args.device,model_kwargs={'dtype':torch.float32},config_kwargs={'vision_config':None,'audio_config':None})
    model.eval(); model.max_seq_length=6400
    model.default_prompt_name=None
    def enc(text):
        return unit(model.encode(text,prompt='',batch_size=args.batch_size,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True))
    names=list(cfg['anchors']); flat=[s for k in names for s in cfg['anchors'][k]]
    tv=enc(flat); anchors=[]; off=0
    for k in names:
        n=len(cfg['anchors'][k]); anchors.append(unit(tv[off:off+n].mean(axis=0))); off+=n
    z=[]
    for start in range(0,len(obs),args.batch_size):
        rows=obs.row.iloc[start:start+args.batch_size].to_numpy()
        def encode_batch():
            mat=matrix[rows,:]; mat=mat.toarray() if sparse.issparse(mat) else np.asarray(mat)
            result=enc([serialize(x,genes,canon) for x in mat])
            if args.device=='mps': torch.mps.synchronize()
            return result
        v,cached=checkpoint_batch(cp,start,len(rows),encode_batch)
        z.append(v)
        if args.device=='mps' and not cached and (start//args.batch_size+1)%25==0: torch.mps.empty_cache()
        print(f'{min(start+args.batch_size,len(obs))}/{len(obs)} cells'+(' (checkpoint)' if cached else ''),flush=True)
    z=np.concatenate(z); patient,p,composition=aggregate(z,obs); sim=p@np.stack(anchors).T
    for j,k in enumerate(names): patient['ccas_'+k]=sim[:,j]
    patient['severity_score']=patient.ccas_severe-patient.ccas_mild
    patient['negative_control_score']=patient.ccas_unrelated_a-patient.ccas_unrelated_b
    metrics={k:evaluate(patient.severe,patient[k],seed=cfg['seed']) for k in ['severity_score','negative_control_score']}
    patient.to_csv(out/'patient_scores.csv',index=False); obs.to_csv(out/'sampled_cells.csv',index=False)
    composition.insert(0,'donor_id',patient.donor_id); composition.to_csv(out/'cell_composition.csv',index=False)
    np.savez_compressed(out/'embeddings.npz',patient=p,cell=z,anchors=np.stack(anchors),anchor_names=names)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    (out/'provenance.json').write_text(json.dumps({'model':MODEL,'revision':revision,'arguments':vars(args)|{'func':args.func.__name__},'config':cfg,'manifest_sha256':hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),'canonical_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'python':platform.python_version(),'packages':{k:md.version(k) for k in ['torch','sentence-transformers','transformers','anndata','numpy','scipy','scikit-learn','huggingface-hub']},'warning':'Exploratory; pretraining overlap unresolved. Permutation assumes exchangeability; no covariate adjustment.'},indent=2))
    a.file.close(); atomic_write(out/'COMPLETE',lambda f:f.write(b'complete\n')); print(json.dumps(metrics,indent=2))

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(required=True)
    i=sub.add_parser('inspect'); i.add_argument('h5ad'); i.set_defaults(func=inspect)
    r=sub.add_parser('run'); r.add_argument('h5ad'); r.add_argument('manifest'); r.add_argument('--config',default='config/pilot.json'); r.add_argument('--out',required=True)
    for k in ['donor-col','sample-col','celltype-col','gene-col','counts']: r.add_argument('--'+k,required=True)
    r.add_argument('--canonical-col',type=int); r.add_argument('--revision',default='main'); r.add_argument('--device',default='cpu'); r.add_argument('--batch-size',type=int,default=4); r.add_argument('--resume',action='store_true'); r.set_defaults(func=run)
    args=p.parse_args(); args.func(args)
if __name__=='__main__': main()
