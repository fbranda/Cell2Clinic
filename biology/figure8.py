#!/usr/bin/env python3
"""Donor-level exploratory biological interpretation for Cell2Clinic.
Run from a directory containing the four original ZIP archives; optional Hallmark GMT.
"""
import argparse, io, zipfile, json, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as td, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES=['Stephenson','COMBAT']; COLORS=['#2166ac','#16827a']
FILES=[('Cell2Clinic_pseudobulk_results.zip','Cell2Clinic_pilot38_results.zip'),('Cell2Clinic_COMBAT_pseudobulk.zip','Cell2Clinic_COMBAT_results.zip')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':11,'axes.titleweight':'bold','svg.fonttype':'none'})
def member(z,s):
    n=[n for n in z.namelist() if n==s or n.endswith('/'+s)]
    assert len(n)==1,n
    return z.read(n[0])
def load(root,files):
    with zipfile.ZipFile(root/files[0]) as z:
        d=dict(np.load(io.BytesIO(member(z,'pseudobulk.npz')),allow_pickle=False)); m=pd.read_csv(io.BytesIO(member(z,'metadata.csv'))); a=json.loads(member(z,'audit.json'))
    with zipfile.ZipFile(root/files[1]) as z:
        p=pd.read_csv(io.BytesIO(member(z,'patient_scores.csv'))); e=dict(np.load(io.BytesIO(member(z,'embeddings.npz')),allow_pickle=False)); s=member(z,'sampled_cells.csv')
    assert hashlib.sha256(s).hexdigest()==a['sampled_cells_sha256']
    assert m.donor_id.tolist()==p.donor_id.tolist()==d['donor_ids'].tolist() and m.donor_id.is_unique
    assert m.sample_id.tolist()==p.sample_id.tolist() and np.array_equal(m.severe,p.severe)
    assert len(set(d['gene_ids']))==len(d['gene_ids']) and len(m)==len(e['patient'])
    return d,m,p,e

def age(v):
    v=str(v); k=re.search(r'(\d+)-year-old',v)
    if k:return float(k[1])
    k=re.fullmatch(r'(\d+)-(\d+)',v)
    if k:return (int(k[1])+int(k[2]))/2
    if v=='>=91':return 95.
    for i,word in enumerate(['first','second','third','fourth','fifth','sixth','seventh','eighth','ninth','tenth']):
        if word+' decade' in v:return 10*i+5.5
    return np.nan

def design(m):
    ages=m['Age' if 'Age' in m else 'development_stage'].map(age).to_numpy(float)
    day=pd.to_numeric(m.Days_from_onset,errors='coerce').to_numpy(float)
    sex=m.sex.map({'male':1.,'female':0.}).to_numpy(float)
    ok=np.isfinite(np.column_stack([ages,day,sex])).all(1)&m.Site.notna().to_numpy()
    cov=np.column_stack([ages[ok],day[ok],sex[ok]])
    assert np.all(cov.std(0)>0)
    cov=(cov-cov.mean(0))/cov.std(0)
    site=pd.get_dummies(m.Site[ok],drop_first=True,dtype=float).to_numpy()
    nuisance=np.column_stack([np.ones(ok.sum()),cov,site]); y=m.severe.to_numpy()[ok]
    X=np.column_stack([nuisance,y]); assert np.linalg.matrix_rank(X)==X.shape[1]
    return ok,X

def bh(p):
    p=np.asarray(p); order=np.argsort(p); q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]; out=np.empty_like(q);out[order]=np.minimum(q,1);return out

def effect(X,Y):
    # OLS on log2(CPM+1) or standardized pathway scores, classical t inference.
    Y=np.asarray(Y); inv=np.linalg.inv(X.T@X); b=inv@X.T@Y; resid=Y-X@b; df=len(X)-X.shape[1]; se=np.sqrt((resid**2).sum(0)/df*inv[-1,-1]); t=np.divide(b[-1],se,out=np.zeros_like(se),where=se>1e-12); p=2*td.sf(abs(t),df); p=np.where(se>1e-12,p,1.)
    return b[-1],se,t,p

def cpm(d,mode):
    x=d[mode+'_counts'].sum(1,dtype=np.int64); return x/np.maximum(x.sum(1,keepdims=True),1)*1e6

def table(ids,symbols,es):
    df=pd.DataFrame({'gene_id':ids,'symbol':symbols});
    for name,(b,se,t,p) in zip(NAMES,es):
        for k,v in [('beta',b),('se',se),('t',t),('p',p),('q',bh(p))]:df[name+'_'+k]=v
    same=np.sign(es[0][0])==np.sign(es[1][0]); df['same_direction']=same; df['replication_p']=np.where(same,np.maximum(es[0][3],es[1][3]),1.);df['replication_q']=bh(df.replication_p)
    return df

def save(fig,base):
    for ext in ['png','svg','tiff']:
        kw={'dpi':400} if ext!='svg' else {}; 
        if ext=='tiff':kw['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(base.with_suffix('.'+ext),facecolor='white',bbox_inches='tight',**kw)
    plt.close(fig)

def gene_panels(ax,bx,g,designs):
    same=g.replication_q<.05
    ax.scatter(g.Stephenson_t[~same],g.COMBAT_t[~same],s=5,alpha=.19,color='#87929e',rasterized=True,linewidths=0)
    ax.scatter(g.Stephenson_t[same],g.COMBAT_t[same],s=12,alpha=.85,color='#b35806',label='Concordant, replication q < 0.05',linewidths=0)
    ax.axhline(0,color='.55',lw=.8);ax.axvline(0,color='.55',lw=.8); ax.set(xlabel='Stephenson severity t statistic',ylabel='COMBAT severity t statistic',title='a  |  Gene-level concordance')
    r=spearmanr(g.Stephenson_t,g.COMBAT_t).statistic;ax.text(.03,.97,f'{len(g):,} genes\nSpearman rho = {r:.2f}\n{same.sum()} replication q < 0.05',transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
    q=g[g.same_direction].sort_values(['replication_p','gene_id']).head(10).copy(); pos=np.arange(len(q))[::-1]
    for j,(n,c,off) in enumerate(zip(NAMES,COLORS,[-.14,.14])):
        df=designs[j].shape[0]-designs[j].shape[1]; bx.errorbar(q[n+'_beta'],pos+off,xerr=td.ppf(.975,df)*q[n+'_se'],fmt='o',ms=4,capsize=2,color=c,label=n)
    labs=[f'{s or gid}'+(' *' if qq<.05 else '') for s,gid,qq in zip(q.symbol,q.gene_id,q.replication_q)];bx.set_yticks(pos,labs);bx.axvline(0,color='.6',ls='--',lw=.8);bx.set(xlabel='Adjusted difference in log2(CPM + 1)',title='b  |  Top concordant signals');bx.legend(frameon=False,fontsize=8,loc='best');return r

def read_gmt(path):
    gs={}
    for l in path.read_text().splitlines():
        if not l.strip():continue
        f=l.split('\t');assert len(f)>2 and f[0].startswith('HALLMARK_');assert f[0] not in gs;gs[f[0]]=set(f[2:])
    assert len(gs)==50, f'Expected 50 Hallmark sets, got {len(gs)}'
    return gs

def partial_r(x,y,X):
    a=x-X@np.linalg.lstsq(X,x,rcond=None)[0];b=y-X@np.linalg.lstsq(X,y,rcond=None)[0];den=np.linalg.norm(a)*np.linalg.norm(b);r=float(a@b/den) if den>1e-12 else 0.;r=np.clip(r,-1+1e-12,1-1e-12);df=len(X)-X.shape[1]-1;return r,2*td.sf(abs(r)*np.sqrt(df/(1-r*r)),df)

def main(root,out,gmt):
    out.mkdir(parents=True,exist_ok=True);data=[load(root,f) for f in FILES];ids=np.intersect1d(*[d[0]['gene_ids'] for d in data]);ix=[pd.Index(d[0]['gene_ids']).get_indexer(ids) for d in data];sym=[d[0]['gene_symbols'][i].astype(str) for d,i in zip(data,ix)];symbols=np.where(sym[0]==sym[1],sym[0],'');ok_design=[design(d[1]) for d in data];ok=[x[0] for x in ok_design];X=[x[1] for x in ok_design]
    y=[d[1].severe.to_numpy() for d in data]; scores=[]
    for j in range(2):
        tr=1-j;sc=StandardScaler().fit(data[tr][3]['patient']);model=LogisticRegression(C=.1,max_iter=5000).fit(sc.transform(data[tr][3]['patient']),y[tr]);scores.append(model.decision_function(sc.transform(data[j][3]['patient'])))
    results={};logs={};filtered={};genes={}
    for mode in ['full','matched']:
        cc=[cpm(d[0],mode)[o][:,i] for d,o,i in zip(data,ok,ix)];keep=np.logical_and(*[(v>=1).mean(0)>=.2 for v in cc]);v=[np.log2(1+x[:,keep]) for x in cc];g=table(ids[keep],symbols[keep],[effect(a,b) for a,b in zip(X,v)]);g.to_csv(out/f'{mode}_gene_effects.csv',index=False);results[mode]={'tested_genes':len(g),'concordant':int(g.same_direction.sum()),'replication_q_lt_005':int((g.replication_q<.05).sum()),'rho':float(spearmanr(g.Stephenson_t,g.COMBAT_t).statistic)};logs[mode]=v;filtered[mode]=keep;genes[mode]=g
    g=genes['full']; fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained');gene_panels(*axs,g,X);save(fig,out/'Figure_8_gene_panels')
    audit={'n_complete_case':dict(zip(NAMES,[int(v.sum()) for v in ok])),'n_severe_complete_case':dict(zip(NAMES,[int(v[o].sum()) for v,o in zip(y,ok)])),'covariates':'age (approximate when grouped), sex, days from symptom onset; site fixed effects where multiple sites','results':results,'gmt':None}
    if gmt:
        gs=read_gmt(gmt); audit['gmt']={'filename':gmt.name,'sha256':hashlib.sha256(gmt.read_bytes()).hexdigest(),'sets':len(gs)};path_tables={}; assoc_tables={}
        for mode in ['full','matched']:
            # Unambiguous symbols only: same symbol in both datasets, one-to-one in shared universe.
            symkeep=symbols[filtered[mode]]; valid=(symkeep!='')&~pd.Series(symbols).duplicated(keep=False).to_numpy()[filtered[mode]]
            v=logs[mode]; z=[StandardScaler().fit_transform(a) for a in v];path=[];Z=[[],[]];coverage=[]
            for k,ss in sorted(gs.items()):
                j=np.flatnonzero(valid&np.isin(symkeep,list(ss))&np.logical_and(*[a.std(0)>1e-12 for a in v]));coverage.append({'pathway':k,'size':len(ss),'mapped':len(j),'retained':len(j)>=15});
                if len(j)<15:continue
                path.append(k)
                for t in range(2):Z[t].append(z[t][:,j].mean(1))
            pd.DataFrame(coverage).to_csv(out/f'{mode}_pathway_coverage.csv',index=False)
            assert len(path)>0
            Z=[StandardScaler().fit_transform(np.array(a).T) for a in Z];pt=table(np.array(path),np.array(path),[effect(a,b) for a,b in zip(X,Z)]).rename(columns={'gene_id':'pathway'}).drop(columns='symbol');pt.to_csv(out/f'{mode}_pathway_effects.csv',index=False);path_tables[mode]=pt
            rows=[]
            for j,n in enumerate(NAMES):
                for score,s in [('Transferred probe',scores[j]),('Original CCAS',data[j][2].severity_score.to_numpy())]:
                    for k,p in enumerate(path):
                        r,pv=partial_r(Z[j][:,k],s[ok[j]],X[j]);rows.append({'cohort':n,'score':score,'pathway':p,'partial_r':r,'p':pv})
            at=pd.DataFrame(rows);at['q']=bh(at.p);at.to_csv(out/f'{mode}_pathway_embedding_associations.csv',index=False);assoc_tables[mode]=at
        # All sets are in supplementary CSV; display up to 12, prioritizing concordant direction, then max p.
        pt=path_tables['full'];at=assoc_tables['full'];top=pt.assign(max_p=pt[[n+'_p' for n in NAMES]].max(axis=1)).sort_values(['same_direction','max_p','pathway'],ascending=[False,True,True]).head(12)
        fig,axs=plt.subplots(2,2,figsize=(12,9.5),layout='constrained');gene_panels(axs[0,0],axs[0,1],g,X)
        labels=[p.replace('HALLMARK_','').replace('_',' ').title()+(' *' if q<.05 else '') for p,q in zip(top.pathway,top.replication_q)]
        V=top[[n+'_beta' for n in NAMES]].to_numpy();mx=max(.1,np.abs(V).max());ax=axs[1,0];im=ax.imshow(V,aspect='auto',cmap='RdBu_r',vmin=-mx,vmax=mx);ax.set_xticks(range(2),NAMES);ax.set_yticks(range(len(labels)),labels,fontsize=8);ax.set_title('c  |  Hallmark score severity associations');fig.colorbar(im,ax=ax,shrink=.7,label='Adjusted difference (score SD)')
        a=at.set_index(['pathway','cohort','score']);cols=[(n,s) for s in ['Transferred probe','Original CCAS'] for n in NAMES];vals=np.array([[a.loc[(p,n,s),'partial_r'] for n,s in cols] for p in top.pathway]);qs=np.array([[a.loc[(p,n,s),'q'] for n,s in cols] for p in top.pathway]);ax=axs[1,1];im=ax.imshow(vals,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1);ax.set_xticks(range(4),['S\nProbe','C\nProbe','S\nCCAS','C\nCCAS']);ax.set_yticks(range(len(labels)),labels,fontsize=8);ax.set_title('d  |  Pathway–embedding associations');fig.colorbar(im,ax=ax,shrink=.7,label='Partial r | severity + covariates');
        for i,j in zip(*np.where(qs<.05)):ax.text(j,i,'*',ha='center',va='center',fontsize=11)
        save(fig,out/'Figure_8')
    (out/'audit.json').write_text(json.dumps(audit,indent=2)); print(json.dumps(audit,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gmt',type=Path);a=p.parse_args()
    with threadpool_limits(limits=1):main(a.root,a.out,a.gmt)
