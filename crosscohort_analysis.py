from pathlib import Path
import sys
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
import os, zipfile, pathlib, json, pandas as pd, numpy as np, io

p=ROOT/'Cell2Clinic_COMBAT_results.zip'
z=zipfile.ZipFile(p)
print([(i.filename,i.file_size) for i in z.infolist()][:100])
def readzip(z, name):
    return z.read(next(n for n in z.namelist() if n.endswith('/'+name) or n==name))
def csv(z,n): return pd.read_csv(io.BytesIO(readzip(z,n)))
def npz(z,n): return np.load(io.BytesIO(readzip(z,n)),allow_pickle=False)
s=zipfile.ZipFile(ROOT/'Cell2Clinic_pilot38_results.zip')
sem=zipfile.ZipFile(ROOT/'Cell2Clinic_semantic_results.zip')
print(sem.namelist())
for zz in [s,z]:
    E=npz(zz,'embeddings.npz')
    print({k:(E[k].shape,E[k].dtype) for k in E.files})
    print(csv(zz,'patient_scores.csv').head(2).to_string(index=False))
    print(csv(zz,'sampled_cells.csv').head(2).to_string(index=False))
    print(readzip(zz,'provenance.json').decode())
print(readzip(z,'analysis_plan.md').decode())
print(csv(z,'combat_metadata_final.csv').head().to_string(index=False))
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from scipy.stats import rankdata, mannwhitneyu, spearmanr
import hashlib
def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
def load(zz):
    p=csv(zz,'patient_scores.csv'); c=csv(zz,'sampled_cells.csv'); e=npz(zz,'embeddings.npz')
    x=e['patient'].astype(float); cells=e['cell'].astype(float); anchors=e['anchors'].astype(float)
    assert p.donor_id.is_unique and c.row.is_unique and len(c)==len(cells) and len(p)==len(x)
    assert np.isfinite(x).all() and np.isfinite(cells).all()
    assert c.merge(p[['donor_id','sample_id','severe']],on=['donor_id','sample_id','severe']).shape[0]==len(c)
    agg=pd.DataFrame(cells).assign(donor=c.donor_id,ctype=c.cell_type).groupby(['donor','ctype']).mean()
    rec=unit(agg.groupby(level=0).mean().loc[p.donor_id].values)
    print('reconstruction',np.max(abs(rec-x)), 'norms',np.linalg.norm(x,axis=1).min(), np.linalg.norm(cells,axis=1).min())
    print('anchor scores',np.max(abs(x@anchors.T-p[['ccas_mild','ccas_severe','ccas_unrelated_a','ccas_unrelated_b']].values)))
    print('patient counts',np.array_equal(c.groupby('donor_id').size().loc[p.donor_id],p.n_cells))
    return p,c,x,cells,anchors
ps,cs,xs,es,as_=load(s)
pc,cc,xc,ec,ac=load(z)
print('anchor cosine',np.sum(unit(as_)*unit(ac),axis=1))
print('manifest hash',hashlib.sha256(readzip(z,'combat_manifest_final.csv')).hexdigest())
print('complete',readzip(z,'COMPLETE'))
print('checkpoint',readzip(z,'checkpoint_state.json').decode())
print('types s',cs.cell_type.unique())
print('types c',cc.cell_type.unique())
print('semantic',[(k,npz(sem,'prompt_embeddings.npz')[k].shape) for k in npz(sem,'prompt_embeddings.npz').files])
print(csv(sem,'paired_contrasts.csv').head().to_string(index=False))
for p,c,x,cell in [(ps,cs,xs,es),(pc,cc,xc,ec)]:
    agg=pd.DataFrame(unit(cell)).assign(donor=c.donor_id,ctype=c.cell_type).groupby(['donor','ctype']).mean()
    rec=unit(agg.groupby(level=0).mean().loc[p.donor_id].values)
    print(np.max(abs(rec-x)))
m=csv(z,'combat_metadata_final.csv').set_index('donor_id').loc[pc.donor_id].reset_index()
assert (m.severe.values==pc.severe.values).all()
assert (m.sample_id.values==pc.sample_id.values).all()
manifest=csv(z,'combat_manifest_final.csv')
print(manifest.columns,manifest.shape,manifest.head())
print('overlap literal',set(ps.donor_id)&set(pc.donor_id))
def auc(y,v): return roc_auc_score(y,v)
def perm(y,v,seed=20261218,n=10000):
    y=np.asarray(y); ranks=rankdata(v); n1=sum(y); n0=len(y)-n1
    obs=auc(y,v); rng=np.random.default_rng(seed)
    sims=np.array([(ranks@rng.permutation(y)-n1*(n1+1)/2)/(n1*n0) for _ in range(n)])
    return (1+np.sum(abs(sims-.5)>=abs(obs-.5)-1e-12))/(n+1)
for p,x,a in [(ps,xs,as_),(pc,xc,ac)]:
    y=p.severe.values; v=p.severity_score.values
    print('auc/p',auc(y,v),perm(y,v),'means',p.groupby('severe')[['ccas_mild','ccas_severe','severity_score']].mean())
    print('anchor cos',a[0]@a[1])
    sim=x@x.T
    sv=np.linalg.svd(x-x.mean(0),compute_uv=False)**2; q=sv/sv.sum()
    print('median sim',np.median(sim[np.triu_indices(len(x),1)]),'mean sim',np.mean(sim[np.triu_indices(len(x),1)]),'eff rank',np.exp(-np.sum(q*np.log(q+1e-300))))
for name,mask in [('first',m.first_observed_hospital_sample),('support',m.max_support_concordant)]:
    print(name,mask.sum(),m.loc[mask,'severe'].sum(),auc(pc.severe[mask],pc.severity_score[mask]),perm(pc.severe[mask],pc.severity_score[mask]))
def probe(): return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=5000,solver='lbfgs'))
ys=ps.severe.values; yc=pc.severe.values
for dim in [768,512,256]:
    a=unit(xs[:,:dim]); b=unit(xc[:,:dim])
    pred=probe().fit(a,ys).predict_proba(b)[:,1]
    rev=probe().fit(b,yc).predict_proba(a)[:,1]
    loo=cross_val_predict(probe(),b,yc,cv=LeaveOneOut(),method='predict_proba')[:,1]
    print('dim',dim,'zero combat',auc(yc,b@(unit(ac[:,:dim])[1]-unit(ac[:,:dim])[0])),'transfer',auc(yc,pred),'reverse',auc(ys,rev),'loo',auc(yc,loo))
pr=csv(sem,'prompts.csv'); pe=npz(sem,'prompt_embeddings.npz')
ms=pd.read_csv(ROOT/'pilot38_metadata.csv').set_index('donor_id').loc[ps.donor_id].reset_index()
print(ms.development_stage.value_counts(), m.Age.value_counts(),ms.Days_from_onset.isna().sum())
print(ms.groupby('severe').Days_from_onset.describe(),m.groupby('severe').Days_from_onset.describe())
print(np.array_equal(pe['prompt_ids'],pr.prompt_id.to_numpy()))
for mode in ['no_prefix','search_query']:
    u=unit(pe[mode].astype(float)); sim=xc@u.T
    results=[]
    for cid,g in pr.dropna(subset=['contrast_id']).groupby('contrast_id'):
        idx1=g.index[g.side=='severe'][0]; idx0=g.index[g.side=='mild'][0]
        results.append((cid,g.category.iloc[0],auc(yc,sim[:,idx1]-sim[:,idx0])))
    df=pd.DataFrame(results,columns=['id','cat','auc'])
    prev=csv(sem,'paired_contrasts.csv').query('mode==@mode and dim==768')
    print(mode,df.auc.describe(),(df.auc<.5).sum(),df.groupby('cat').auc.median(),spearmanr(df.merge(prev,left_on='id',right_on='contrast_id').auc,df.merge(prev,left_on='id',right_on='contrast_id').auroc).statistic)
    for cat in ['clinical','physiology','support']:
        idx1=pr.index[(pr.category==cat)&(pr.side=='severe')]; idx0=pr.index[(pr.category==cat)&(pr.side=='mild')]
        print(cat,auc(yc,xc@(unit(u[idx1].mean(0))-unit(u[idx0].mean(0)))))
import re
def age_s(v):
    nums=re.search(r'(\d+)-year-old',v)
    if nums:return float(nums.group(1))
    decades=['first','second','third','fourth','fifth','sixth','seventh','eighth','ninth','tenth']
    return next((10*i+5.5 for i,d in enumerate(decades) if d+' decade' in v),np.nan)
def age_c(v):
    if v=='>=91':return 95.
    a,b=map(float,v.split('-'));return (a+b)/2
def clin(m,which):
    age=m.development_stage.map(age_s) if which=='s' else m.Age.map(age_c)
    return np.column_stack([age,(m.sex=='male').astype(float),m.Days_from_onset])
from sklearn.impute import SimpleImputer
def clinical_probe():
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=5000))
aa,bb=clin(ms,'s'),clin(m,'c')
def bootstrap(y, scores, n=10000, seed=20261218):
    y=np.asarray(y); scores=np.asarray(scores)
    if scores.ndim==1:scores=scores[:,None]
    r=np.random.default_rng(seed)
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    i=r.choice(pos,(n,len(pos))); j=r.choice(neg,(n,len(neg)))
    v=scores[i][:,:,None,:]-scores[j][:,None,:,:]
    aucs=((v>0)+.5*(v==0)).mean((1,2))
    return np.quantile(aucs,[.025,.975],axis=0),aucs
fwd=probe().fit(xs,ys).predict_proba(xc)[:,1]
rev=probe().fit(xc,yc).predict_proba(xs)[:,1]
cl=clinical_probe().fit(aa,ys).predict_proba(bb)[:,1]
print('clinical',auc(yc,cl), 'age only',auc(yc,bb[:,0]),'duration only',auc(yc,bb[:,2]))
for y,pred in [(yc,fwd),(ys,rev),(yc,cl)]:
    print('auc ci',auc(y,pred),bootstrap(y,pred)[0].ravel())
ci,bs=bootstrap(yc,np.column_stack([fwd,cl,-pc.severity_score,pc.severity_score]))
print('delta vs clin',auc(yc,fwd)-auc(yc,cl),np.quantile(bs[:,0]-bs[:,1],[.025,.975]))
print('delta vs reversed',auc(yc,fwd)-auc(yc,-pc.severity_score),np.quantile(bs[:,0]-bs[:,2],[.025,.975]))
for k in ['first_observed_hospital_sample','max_support_concordant']:
    mask=m[k].to_numpy()
    print(k,auc(yc[mask],fwd[mask]),auc(yc[mask],cl[mask]))
# broad harmonization
map_s={'CD4':'CD4','CD8':'CD8','B_cell':'B','NK_16hi':'NK','NK_56hi':'NK','CD14':'Mono','CD16':'Mono','DCs':'DC','pDC':'DC','HSC':'HSC','Plasmablast':'PB','MAIT':'MAIT','gdT':'gdT'}
map_c={'CD4-positive, alpha-beta T cell':'CD4','CD8-positive, alpha-beta T cell':'CD8','B cell':'B','natural killer cell':'NK','classical monocyte':'Mono','non-classical monocyte':'Mono','dendritic cell':'DC','hematopoietic stem cell':'HSC','plasmablast':'PB','mucosal-associated invariant T cell':'MAIT','gamma-delta T cell':'gdT'}
def broad(p,c,e,mp):
    g=c.cell_type.map(mp)
    keep=g.notna()
    a=pd.DataFrame(e[keep]).assign(donor=c.donor_id[keep].values,ctype=g[keep].values).groupby(['donor','ctype']).mean()
    return unit(a.groupby(level=0).mean().loc[p.donor_id].values),pd.crosstab(c.donor_id[keep],g[keep]).reindex(index=p.donor_id,columns=sorted(set(mp.values())),fill_value=0).values
hs,prs=broad(ps,cs,es,map_s); hc,prc=broad(pc,cc,ec,map_c)
hp=probe().fit(hs,ys).predict_proba(hc)[:,1]
cp=probe().fit(prs>0,ys).predict_proba(prc>0)[:,1]
print('harm',auc(yc,hc@(ac[1]-ac[0])),auc(ys,hs@(as_[1]-as_[0])),auc(yc,hp),auc(yc,cp),bootstrap(yc,hp)[0].ravel())
print('excluded cells',cs.cell_type.map(map_s).isna().sum(),cc.cell_type.map(map_c).isna().sum())

# Fixed predictions for independent auditing (donor level).
out=ROOT/'combat_crosscohort_predictions.csv'
pd.DataFrame({'donor_id':pc.donor_id,'severe':yc,'original_ccas':pc.severity_score,
              'transfer_native':fwd,'transfer_harmonized':hp,'clinical_transfer':cl,
              'presence_transfer':cp}).to_csv(out,index=False)
print('Wrote',out)
