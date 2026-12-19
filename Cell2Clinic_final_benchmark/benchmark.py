import argparse, io, zipfile, hashlib, json, re, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

MAP_S={'CD4':'CD4','CD8':'CD8','B_cell':'B','NK_16hi':'NK','NK_56hi':'NK','CD14':'Mono','CD16':'Mono','DCs':'DC','pDC':'DC','HSC':'HSC','Plasmablast':'PB','MAIT':'MAIT','gdT':'gdT'}
MAP_C={'CD4-positive, alpha-beta T cell':'CD4','CD8-positive, alpha-beta T cell':'CD8','B cell':'B','natural killer cell':'NK','classical monocyte':'Mono','non-classical monocyte':'Mono','dendritic cell':'DC','hematopoietic stem cell':'HSC','plasmablast':'PB','mucosal-associated invariant T cell':'MAIT','gamma-delta T cell':'gdT'}
TYPES=sorted(set(MAP_S.values()))
def member(z,s):
    matches=[n for n in z.namelist() if n.endswith('/'+s) or n==s]
    assert len(matches)==1, matches
    return z.read(matches[0])
def load(root,pb,emb):
    with zipfile.ZipFile(root/pb) as z:
        a=json.loads(member(z,'audit.json'))
        d=dict(np.load(io.BytesIO(member(z,'pseudobulk.npz')),allow_pickle=False))
        m=pd.read_csv(io.BytesIO(member(z,'metadata.csv')))
    with zipfile.ZipFile(root/emb) as z:
        b=member(z,'sampled_cells.csv')
        s=pd.read_csv(io.BytesIO(b))
        e=dict(np.load(io.BytesIO(member(z,'embeddings.npz')),allow_pickle=False))
        p=pd.read_csv(io.BytesIO(member(z,'patient_scores.csv')))
    assert hashlib.sha256(b).hexdigest()==a['sampled_cells_sha256']
    assert m.donor_id.tolist()==p.donor_id.tolist()==d['donor_ids'].tolist()
    assert m.donor_id.is_unique and s.row.is_unique
    assert m.sample_id.tolist()==p.sample_id.tolist() and np.array_equal(m.severe,p.severe)
    assert np.array_equal(pd.crosstab(s.donor_id,s.cell_type).reindex(index=d['donor_ids'],columns=d['cell_types'],fill_value=0),d['matched_n_cells'])
    assert len(s)==len(e['cell']) and len(m)==len(e['patient'])
    assert np.isfinite(e['cell']).all() and np.isfinite(e['patient']).all()
    assert len(set(d['gene_ids']))==len(d['gene_ids'])
    for k in ['matched','full']:
        assert np.issubdtype(d[k+'_counts'].dtype,np.integer) and (d[k+'_counts']>=0).all()
        assert np.array_equal(d[k+'_counts'].sum(axis=-1)==0,d[k+'_n_cells']==0)
    assert (d['full_n_cells']>=d['matched_n_cells']).all()
    return d,m,e,p,s
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def cpm(x):
    return x/np.maximum(x.sum(axis=-1,keepdims=True),1)*1e6
def age_s(v):
    v=str(v); nums=re.search(r'(\d+)-year-old',v)
    if nums:return float(nums.group(1))
    decades=['first','second','third','fourth','fifth','sixth','seventh','eighth','ninth','tenth']
    return next((10*i+5.5 for i,d in enumerate(decades) if d+' decade' in v),np.nan)
def age_c(v):
    if v=='>=91':return 95.
    try:
        a,b=map(float,v.split('-'));return (a+b)/2
    except (ValueError,AttributeError):return np.nan
def prepare(cohort,g,mp,which):
    d,m,e,p,s=cohort
    idx=pd.Index(d['gene_ids']).get_indexer(g)
    assert (idx>=0).all()
    out={'y':m.severe.to_numpy(),'meta':m,'embedding_native':e['patient'].astype(float),
         'CCAS':p.severity_score.to_numpy(),'negative_control':p.negative_control_score.to_numpy()}
    age=m.development_stage.map(age_s) if which=='S' else m.Age.map(age_c)
    out['clinical']=np.column_stack([age,(m.sex=='male').astype(float),m.Days_from_onset])
    ct=s.cell_type.map(mp); keep=ct.notna()
    agg=pd.DataFrame(e['cell'][keep]).assign(donor=s.donor_id[keep].values,ctype=ct[keep].values).groupby(['donor','ctype']).mean()
    out['embedding_harmonized']=unit(agg.groupby(level=0).mean().loc[m.donor_id].to_numpy(dtype=float))
    for k in ['matched','full']:
        raw=d[k+'_counts']; n=d[k+'_n_cells']
        # All annotated cells for pooled; common Ensembl gene universe.
        out[k+'_pooled']=cpm(raw.sum(axis=1)[:,idx].astype(float))
        # Ten approximate common cell categories, same mapping as harmonized embedding.
        h=np.stack([raw[:,[mp.get(t)==c for t in d['cell_types']],:].sum(axis=1)[:,idx] for c in TYPES],axis=1)
        hn=np.stack([n[:,[mp.get(t)==c for t in d['cell_types']]].sum(axis=1) for c in TYPES],axis=1)
        out[k+'_celltype']=cpm(h.astype(float))
        out[k+'_n']=hn
        out[k+'_presence']=(hn>0).astype(float)
        out[k+'_composition']=np.sqrt(hn/np.maximum(hn.sum(axis=1,keepdims=True),1))
        out[k+'_excluded']=int(n.sum()-hn.sum())
    return out
def select(a,n):
    eligible=np.flatnonzero((a>=1).mean(axis=0)>=.2)
    variance=np.log1p(a[:,eligible]).var(axis=0)
    return eligible[np.argsort(-variance,kind='stable')[:n]]
def pcs(a,b):
    p=PCA(n_components=min(10,len(a)-1,a.shape[1]),svd_solver='full')
    return p.fit_transform(a),p.transform(b)
def pooled(a,b):
    idx=select(a,1000)
    return pcs(np.log1p(a[:,idx]),np.log1p(b[:,idx]))
def celltype(a,b,an,bn):
    A=[];B=[]
    for j in range(a.shape[1]):
        present=an[:,j]>0
        if present.sum()<5:continue
        idx=select(a[present,j],200)
        if not len(idx):continue
        ar=np.log1p(a[:,j,idx]);br=np.log1p(b[:,j,idx])
        mu=ar[present].mean(axis=0)
        ar-=mu;br-=mu
        ar[~present]=0;br[bn[:,j]==0]=0
        A.append(ar);B.append(br)
    return pcs(np.concatenate(A,axis=1),np.concatenate(B,axis=1))
def pairs(a,b):
    f={k:(a[k],b[k]) for k in ['embedding_native','embedding_harmonized','matched_presence','full_presence','full_composition','clinical']}
    for k in ['matched','full']:
        f[k+'_pooled']=pooled(a[k+'_pooled'],b[k+'_pooled'])
        eligible=np.flatnonzero((a[k+'_pooled']>=1).mean(axis=0)>=.2)
        top=select(a[k+'_pooled'],1000)
        f[k+'_pooled_hvg_direct']=(np.log1p(a[k+'_pooled'][:,top]),np.log1p(b[k+'_pooled'][:,top]))
        f[k+'_pooled_all_detected_direct']=(np.log1p(a[k+'_pooled'][:,eligible]),np.log1p(b[k+'_pooled'][:,eligible]))
        f[k+'_celltype']=celltype(a[k+'_celltype'],b[k+'_celltype'],a[k+'_n'],b[k+'_n'])
    imp=SimpleImputer(strategy='median').fit(f['clinical'][0])
    f['clinical']=tuple(imp.transform(t) for t in f['clinical'])
    def combine(name,*keys):
        f[name]=tuple(np.concatenate([f[k][i] for k in keys],axis=1) for i in [0,1])
    combine('matched_celltype_plus_presence','matched_celltype','matched_presence')
    combine('full_celltype_plus_composition','full_celltype','full_composition')
    combine('embedding_plus_presence','embedding_native','matched_presence')
    combine('embedding_plus_clinical','embedding_native','clinical')
    combine('clinical_plus_composition','clinical','full_composition')
    combine('matched_pooled_plus_clinical','matched_pooled','clinical')
    combine('full_pooled_plus_clinical','full_pooled','clinical')
    combine('embedding_plus_matched_pooled','embedding_native','matched_pooled')
    combine('embedding_plus_full_pooled','embedding_native','full_pooled')
    combine('matched_celltype_plus_presence_clinical','matched_celltype_plus_presence','clinical')
    combine('full_celltype_plus_composition_clinical','full_celltype_plus_composition','clinical')
    combine('integrated_matched','embedding_native','matched_celltype_plus_presence','clinical')
    combine('integrated_full','embedding_native','full_celltype_plus_composition','clinical')
    return f
def predict(a,b):
    f=pairs(a,b)
    p={'CCAS':b['CCAS'],'negative_control':b['negative_control']}
    for k,(x,z) in f.items():
        sc=StandardScaler().fit(x)
        model=LogisticRegression(C=.1,max_iter=5000,solver='lbfgs').fit(sc.transform(x),a['y'])
        p[k]=model.decision_function(sc.transform(z))
    return p
def boot(y,p,sites,n=10000):
    # Fixed predictions; resample independently within test site and label.
    # Overall AUROC uses all pairs; stratified AUROC uses only within-site pairs.
    rng=np.random.default_rng(20261219)
    groups={(g,v):np.flatnonzero((sites==g)&(y==v)) for g in sorted(set(sites)) for v in [0,1]}
    w={k:rng.multinomial(len(idx),np.ones(len(idx))/len(idx),size=n) for k,idx in groups.items() if len(idx)}
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    wp=np.zeros((n,len(pos)));wn=np.zeros((n,len(neg)))
    for (g,v),idx in groups.items():
        if len(idx):
            (wp if v else wn)[:,np.searchsorted(pos if v else neg,idx)]=w[g,v]
    mask=sites[pos,None]==sites[neg][None,:]
    diff=p[pos,None]-p[neg][None,:]
    mat=(diff>0)+.5*(diff==0)
    overall=np.einsum('bi,ij,bj->b',wp,mat,wn)/(len(pos)*len(neg))
    strat=np.einsum('bi,ij,bj->b',wp,mat*mask,wn)/mask.sum()
    return overall,strat
def evaluate(a,b,direction):
    p=predict(a,b); y=b['y']; sites=b['meta'].Site.to_numpy()
    mets=[];boots={};delta=[]
    for name,pred in p.items():
        assert np.isfinite(pred).all()
        overall,strat=boot(y,pred,sites)
        boots[name]=(overall,strat)
        denom=0;num=0
        for g in sorted(set(sites)):
            idx=sites==g; w=int(y[idx].sum()*(idx.sum()-y[idx].sum()))
            if w: num+=w*roc_auc_score(y[idx],pred[idx]);denom+=w
        mets.append(dict(direction=direction,method=name,auroc=roc_auc_score(y,pred),
                         ci_low=np.quantile(overall,.025),ci_high=np.quantile(overall,.975),
                         auprc=average_precision_score(y,pred),stratified_auroc=num/denom,
                         strat_ci_low=np.quantile(strat,.025),strat_ci_high=np.quantile(strat,.975)))
    m=pd.DataFrame(mets).set_index('method')
    comparisons=[('embedding_native',k) for k in ['clinical','matched_presence','full_composition','matched_pooled','full_pooled','matched_celltype','full_celltype','matched_celltype_plus_presence','full_celltype_plus_composition','clinical_plus_composition','matched_pooled_hvg_direct','full_pooled_hvg_direct','matched_pooled_all_detected_direct','full_pooled_all_detected_direct']]
    comparisons += [('embedding_harmonized','matched_celltype'),('embedding_harmonized','matched_celltype_plus_presence'),
                    ('embedding_plus_matched_pooled','matched_pooled'),('embedding_plus_full_pooled','full_pooled'),
                    ('embedding_plus_clinical','clinical'),('integrated_matched','matched_celltype_plus_presence_clinical'),
                    ('integrated_full','full_celltype_plus_composition_clinical'),
                    ('embedding_plus_matched_pooled','embedding_native'),('embedding_plus_full_pooled','embedding_native')]
    for x,z in comparisons:
        ar=boots[x][0]-boots[z][0];st=boots[x][1]-boots[z][1]
        delta.append(dict(direction=direction,comparison=x+' minus '+z,
                          delta_auc=m.loc[x,'auroc']-m.loc[z,'auroc'],ci_low=np.quantile(ar,.025),ci_high=np.quantile(ar,.975),
                          delta_stratified_auc=m.loc[x,'stratified_auroc']-m.loc[z,'stratified_auroc'],
                          strat_ci_low=np.quantile(st,.025),strat_ci_high=np.quantile(st,.975)))
    return m.reset_index(),pd.DataFrame(delta),pd.concat([b['meta'][['donor_id','severe','Site']],pd.DataFrame(p)],axis=1).assign(direction=direction)
def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    s=load(root,'Cell2Clinic_pseudobulk_results.zip','Cell2Clinic_pilot38_results.zip')
    c=load(root,'Cell2Clinic_COMBAT_pseudobulk.zip','Cell2Clinic_COMBAT_results.zip')
    g=np.intersect1d(s[0]['gene_ids'],c[0]['gene_ids'])
    with threadpool_limits(limits=1):
        a=prepare(s,g,MAP_S,'S');b=prepare(c,g,MAP_C,'C')
        runs=[evaluate(a,b,'Stephenson_to_COMBAT'),evaluate(b,a,'COMBAT_to_Stephenson')]
    for i,name in enumerate(['metrics.csv','paired_differences.csv','predictions.csv']):
        pd.concat([r[i] for r in runs],ignore_index=True).to_csv(out/name,index=False)
    audit={'shared_ensembl_ids':len(g),'harmonized_types':TYPES,
           'excluded_from_harmonized':{label:{k:int(d[k+'_excluded']) for k in ['matched','full']} for label,d in [('Stephenson',a),('COMBAT',b)]},
           'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,
           'missing_clinical':{label:np.isnan(d['clinical']).sum(axis=0).tolist() for label,d in [('Stephenson',a),('COMBAT',b)]}}
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    pd.DataFrame({'gene_id':g}).to_csv(out/'common_genes.csv',index=False)
    print(json.dumps(audit,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();main(args.root,args.out)
