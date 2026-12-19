"""Exploratory post-pilot benchmark. No clinical use. Does not encode cells."""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

SEED=20261218
DIMS=(768,512,256)

def unit(x):
    x=np.asarray(x,dtype=np.float32)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or (n<=1e-12).any(): raise ValueError('Invalid embedding')
    return x/n

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(pilot,metadata):
    pilot=Path(pilot)
    p=pd.read_csv(pilot/'patient_scores.csv',dtype={'donor_id':str,'sample_id':str})
    cells=pd.read_csv(pilot/'sampled_cells.csv',dtype={'donor_id':str,'sample_id':str})
    m=pd.read_csv(metadata,dtype={'donor_id':str,'sample_id':str})
    if p.donor_id.duplicated().any() or m.donor_id.duplicated().any(): raise ValueError('Duplicate donor')
    p=p.merge(m[['donor_id','sample_id','Site','severe']],on=['donor_id','sample_id','severe'],how='left',validate='one_to_one',sort=False)
    if p.Site.isna().any(): raise ValueError('Missing matched metadata')
    with np.load(pilot/'embeddings.npz',allow_pickle=False) as f:
        z={k:f[k] for k in f.files}
    if z['patient'].shape!=(len(p),768) or z['cell'].shape!=(len(cells),768): raise ValueError('Unexpected dimensions')
    if list(z['anchor_names'])!=['mild','severe','unrelated_a','unrelated_b']: raise ValueError('Unexpected anchor order')
    rebuilt=aggregate(z['cell'],cells,p)
    if not np.allclose(rebuilt,z['patient'],atol=2e-6): raise ValueError('Patient embedding order mismatch')
    sim=z['patient']@z['anchors'].T
    if not np.allclose(sim[:,1]-sim[:,0],p.severity_score,atol=2e-6): raise ValueError('Original score mismatch')
    return p,cells,z,json.loads((pilot/'provenance.json').read_text())

def aggregate(z,cells,p):
    z=unit(z); out=[]
    for row in p.itertuples():
        df=cells[(cells.donor_id==row.donor_id)&(cells.sample_id==row.sample_id)]
        if df.empty or set(df.severe)!={row.severe}: raise ValueError('Bad cell mapping')
        out.append(unit(np.mean([z[g.index.to_numpy()].mean(0) for _,g in df.groupby('cell_type',sort=True)],axis=0)))
    return np.stack(out)

def strat_auc(y,s,site):
    vals=[]; weights=[]
    for k in np.unique(site):
        mask=site==k; yy=y[mask]; ss=s[mask]
        if len(set(yy))==2:
            vals.append(roc_auc_score(yy,ss)); weights.append(sum(yy)*sum(1-yy))
    return float(np.average(vals,weights=weights)) if weights else np.nan

def metrics(y,s,site):
    return dict(auroc=roc_auc_score(y,s),average_precision=average_precision_score(y,s),site_stratified_auroc=strat_auc(y,s,site))

def bootstrap(y,s,site,n=2000):
    # Conditional on observed site/class counts; paired patient resamples.
    rng=np.random.default_rng(SEED); groups=[np.where((site==k)&(y==j))[0] for k in np.unique(site) for j in (0,1)]
    # Bootstrap pairwise concordance using multiplicity weights, including ties.
    pos=np.where(y==1)[0]; neg=np.where(y==0)[0]
    comp=(s[pos,None]>s[None,neg]).astype(float)+.5*(s[pos,None]==s[None,neg])
    within=(site[pos,None]==site[None,neg])
    weights=np.zeros((n,len(y)),dtype=float)
    for g in groups:
        if len(g): weights[:,g]=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=n)
    wp=weights[:,pos]; wn=weights[:,neg]
    overall=np.einsum('bi,ij,bj->b',wp,comp,wn)/(len(pos)*len(neg))
    strat=np.einsum('bi,ij,bj->b',wp,comp*within,wn)/within.sum()
    return np.quantile(np.stack([overall,strat],axis=1),[.025,.975],axis=0).T.tolist()

def loso(y,x,site):
    pred=np.full(len(y),np.nan)
    for k in np.unique(site):
        test=site==k
        fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=3000,solver='lbfgs'))
        fit.fit(x[~test],y[~test]);pred[test]=fit.decision_function(x[test])
    return strat_auc(y,pred,site)

def geometry(x):
    x=unit(x); sim=x@x.T; pair=sim[np.triu_indices(len(x),1)]
    eig=np.linalg.svd(x-x.mean(0),compute_uv=False)**2
    eig=eig[eig>1e-10]; q=eig/eig.sum()
    return dict(mean_pairwise_cosine=float(pair.mean()),median_pairwise_cosine=float(np.median(pair)),mean_vector_norm=float(np.linalg.norm(x.mean(0))),effective_rank_entropy=float(np.exp(-(q*np.log(q)).sum())),participation_ratio=float(1/(q*q).sum()),max_centered_rank=min(len(x)-1,x.shape[1]))

def compression(p,cells,z,out,n_boot):
    y=p.severe.to_numpy(int); site=p.Site.to_numpy(); orig=p.severity_score.to_numpy(); rows=[]; geom=[]
    for d in DIMS:
        a=unit(z['anchors'][:,:d]); patient=unit(z['patient'][:,:d]); rebuilt=aggregate(z['cell'][:,:d],cells,p)
        for mode,x in [('patient_first',patient),('cell_first',rebuilt)]:
            scores=x@a.T; s=scores[:,1]-scores[:,0]; neg=scores[:,2]-scores[:,3]
            row=dict(dim=d,mode=mode,**metrics(y,s,site),negative_control_auroc=roc_auc_score(y,neg),spearman_vs_original=spearmanr(s,orig).statistic,loso_probe_stratified_auroc=loso(y,x,site))
            if n_boot:
                ci=bootstrap(y,s,site,n_boot);row.update(auc_lo=ci[0][0],auc_hi=ci[0][1],strat_auc_lo=ci[1][0],strat_auc_hi=ci[1][1])
            rows.append(row); geom.append(dict(dim=d,mode=mode,**geometry(x)))
    pd.DataFrame(rows).to_csv(out/'compression.csv',index=False);pd.DataFrame(geom).to_csv(out/'geometry.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

def encode(pilot_prov,prompts,z,out,device,batch):
    import torch
    from sentence_transformers import SentenceTransformer
    from importlib.metadata import version
    model=SentenceTransformer(pilot_prov['model'],revision=pilot_prov['revision'],device=device,model_kwargs={'dtype':torch.float32},config_kwargs={'vision_config':None,'audio_config':None})
    model.eval();model.max_seq_length=6400;model.default_prompt_name=None
    def enc(text,prompt_name=None):
        kwargs={'prompt':''} if prompt_name is None else {'prompt_name':prompt_name}
        return unit(model.encode(text,**kwargs,batch_size=batch,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True))
    anchors=pilot_prov['config']['anchors']; texts=[s for k in anchors for s in anchors[k]]
    av=enc(texts); off=0; check=[]
    for k in anchors:
        n=len(anchors[k]);check.append(unit(av[off:off+n].mean(0)));off+=n
    check=np.stack(check);diff=float(np.max(np.abs(check-z['anchors'])))
    cos=np.sum(check*z['anchors'],axis=1).tolist()
    # Reproduction must be close before comparing with cached cellular vectors.
    (out/'anchor_reproduction.json').write_text(json.dumps({'max_abs_difference':diff,'cosine_per_anchor':cos},indent=2))
    if min(cos)<.99999 or diff>0.001: raise RuntimeError('Original anchor reproduction failed; inspect before analysis')
    v=enc(prompts.text.tolist()); vq=enc(prompts.text.tolist(),'SearchQuery')
    np.savez_compressed(out/'prompt_embeddings.npz',no_prefix=v,search_query=vq,original_anchor_members=av,prompt_ids=prompts.prompt_id.to_numpy(str))
    (out/'model_run.json').write_text(json.dumps({'model':pilot_prov['model'],'revision':pilot_prov['revision'],'device':device,'batch_size':batch,'precision':'float32','python':platform.python_version(),'packages':{k:version(k) for k in ['torch','sentence-transformers','transformers','numpy','scikit-learn']}},indent=2))

def benchmark(p,z,prompts,out,embfile):
    with np.load(embfile,allow_pickle=False) as f: v={k:f[k] for k in f.files}
    if list(v['prompt_ids'])!=list(prompts.prompt_id): raise ValueError('Prompt ID mismatch')
    y=p.severe.to_numpy(int);site=p.Site.to_numpy();orig=p.severity_score.to_numpy(); rows=[]; individual=[]; score_rows=[]; group_rows=[]; contrast_rows=[]
    for mode in ('no_prefix','search_query'):
        if v[mode].shape!=(len(prompts),768): raise ValueError('Prompt shape mismatch')
        for d in DIMS:
            x=unit(z['patient'][:,:d]); t=unit(v[mode][:,:d]); sim=x@t.T
            for j,r in enumerate(prompts.itertuples()):
                individual.append(dict(mode=mode,dim=d,prompt_id=r.prompt_id,category=r.category,**metrics(y,sim[:,j],site)))
                for i,donor in enumerate(p.donor_id):score_rows.append(dict(mode=mode,dim=d,donor_id=donor,prompt_id=r.prompt_id,similarity=float(sim[i,j])))
            for k,df in prompts[prompts.contrast_id!=''].groupby('contrast_id',sort=True):
                lo=df.index[df.side=='mild'][0];hi=df.index[df.side=='severe'][0]; s=sim[:,hi]-sim[:,lo]
                rows.append(dict(mode=mode,dim=d,contrast_id=k,category=df.category.iloc[0],**metrics(y,s,site),spearman_vs_original=spearmanr(s,orig).statistic,anchor_cosine=float(t[hi]@t[lo])))
                for i,donor in enumerate(p.donor_id):contrast_rows.append(dict(mode=mode,dim=d,donor_id=donor,contrast_id=k,score=float(s[i])))
            for cat in ['clinical','physiology','support']:
                df=prompts[prompts.category==cat]; lo=unit(t[df.index[df.side=='mild']].mean(0));hi=unit(t[df.index[df.side=='severe']].mean(0));s=x@(hi-lo)
                group_rows.append(dict(mode=mode,dim=d,category=cat,**metrics(y,s,site),spearman_vs_original=spearmanr(s,orig).statistic))
            # Unrelated and biological constructs are separate exploratory single-anchor analyses.
    pairs=pd.DataFrame(rows);pairs.to_csv(out/'paired_contrasts.csv',index=False)
    pd.DataFrame(individual).to_csv(out/'single_prompt_metrics.csv',index=False)
    pd.DataFrame(score_rows).to_csv(out/'patient_prompt_similarities.csv',index=False)
    pd.DataFrame(contrast_rows).to_csv(out/'patient_contrast_scores.csv',index=False)
    pd.DataFrame(group_rows).to_csv(out/'ensemble_metrics.csv',index=False)
    summary=pairs.groupby(['mode','dim','category']).agg(n_pairs=('auroc','size'),median_auc=('auroc','median'),min_auc=('auroc','min'),max_auc=('auroc','max'),fraction_below_chance=('auroc',lambda x:float((x<.5).mean())),median_strat_auc=('site_stratified_auroc','median'),median_rank_correlation=('spearman_vs_original','median')).reset_index()
    summary.to_csv(out/'prompt_summary.csv',index=False);print(summary.to_string(index=False))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',required=True);ap.add_argument('--metadata',required=True);ap.add_argument('--out',required=True);ap.add_argument('--prompts',default=str(Path(__file__).with_name('prompts.csv')));ap.add_argument('--device',default='cpu');ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--compression-only',action='store_true');ap.add_argument('--prompt-embeddings');ap.add_argument('--bootstrap',type=int,default=2000);args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    p,cells,z,prov=load(args.pilot,args.metadata);prompts=pd.read_csv(args.prompts,keep_default_na=False)
    if len(prompts)!=100 or prompts.prompt_id.duplicated().any() or prompts.text.duplicated().any(): raise ValueError('Expected 100 distinct prompts')
    for k,df in prompts[prompts.contrast_id!=''].groupby('contrast_id'):
        if len(df)!=2 or set(df.side)!={'mild','severe'}: raise ValueError('Malformed contrast '+k)
    (out/'analysis_provenance.json').write_text(json.dumps({'exploratory':True,'pilot_embeddings_sha256':sha(Path(args.pilot)/'embeddings.npz'),'patient_scores_sha256':sha(Path(args.pilot)/'patient_scores.csv'),'metadata_sha256':sha(args.metadata),'prompts_sha256':sha(args.prompts),'n_patients':len(p),'n_cells':len(cells),'original_revision':prov['revision'],'seed':SEED,'args':vars(args)},indent=2))
    compression(p,cells,z,out,args.bootstrap)
    if not args.compression_only:
        if args.prompt_embeddings: emb=Path(args.prompt_embeddings)
        else: encode(prov,prompts,z,out,args.device,args.batch_size);emb=out/'prompt_embeddings.npz'
        benchmark(p,z,prompts,out,emb)
if __name__=='__main__': main()
