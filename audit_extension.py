import argparse, sys, json, shutil
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

def main(root,out):
    sys.path.insert(0,str(Path(__file__).parent/'Cell2Clinic_final_benchmark'))
    import benchmark as b
    s=b.load(root,'Cell2Clinic_pseudobulk_results.zip','Cell2Clinic_pilot38_results.zip');c=b.load(root,'Cell2Clinic_COMBAT_pseudobulk.zip','Cell2Clinic_COMBAT_results.zip')
    g=np.intersect1d(s[0]['gene_ids'],c[0]['gene_ids'])
    a=b.prepare(s,g,b.MAP_S,'S');z=b.prepare(c,g,b.MAP_C,'C')
    rows=[];delta=[];preds=[]; timing=[]
    for train,test,direction in [(a,z,'Stephenson_to_COMBAT'),(z,a,'COMBAT_to_Stephenson')]:
        y=train['y'];yt=test['y'];sites=test['meta'].Site.to_numpy(); f=b.pairs(train,test)
        blocks=['clinical','embedding_native','matched_pooled_hvg_direct','full_pooled_hvg_direct']
        X={}
        for k in blocks:
            sc=StandardScaler().fit(f[k][0]);X[k]=[sc.transform(v) for v in f[k]]
        # Equal total expected squared norm across blocks, preserving the original scale of the first block.
        configs={'embedding':('embedding_native',),'matched_HVG':('matched_pooled_hvg_direct',),'full_HVG':('full_pooled_hvg_direct',),'clinical':('clinical',),'matched_HVG_plus_embedding':('matched_pooled_hvg_direct','embedding_native'),'full_HVG_plus_embedding':('full_pooled_hvg_direct','embedding_native'),'matched_HVG_plus_clinical':('matched_pooled_hvg_direct','clinical'),'full_HVG_plus_clinical':('full_pooled_hvg_direct','clinical'),'matched_HVG_plus_clinical_plus_embedding':('matched_pooled_hvg_direct','clinical','embedding_native'),'full_HVG_plus_clinical_plus_embedding':('full_pooled_hvg_direct','clinical','embedding_native'),'clinical_plus_embedding':('clinical','embedding_native')}
        pp={}
        for name,keys in configs.items():
            dim=X[keys[0]][0].shape[1]
            for mode in (['unweighted','balanced'] if len(keys)>1 else ['unweighted']):
                kname=name+'_'+mode
                xx=[np.concatenate([X[k][i]*(np.sqrt(dim/X[k][0].shape[1]) if mode=='balanced' else 1.) for k in keys],axis=1) for i in [0,1]]
                pp[kname]=LogisticRegression(C=.1,max_iter=5000).fit(xx[0],y).decision_function(xx[1])
        # training-only linear residualization of representation on clinical covariates; sensitivity, not causal adjustment.
        for name,k in [('embedding','embedding_native'),('matched_HVG','matched_pooled_hvg_direct'),('full_HVG','full_pooled_hvg_direct')]:
            rr=Ridge(alpha=1.).fit(X['clinical'][0],X[k][0]);xx=[X[k][i]-rr.predict(X['clinical'][i]) for i in [0,1]]
            sc=StandardScaler().fit(xx[0]);pp[name+'_clinical_residual']=LogisticRegression(C=.1,max_iter=5000).fit(sc.transform(xx[0]),y).decision_function(sc.transform(xx[1]))
        bs={k:b.boot(yt,v,sites) for k,v in pp.items()}; auc={k:roc_auc_score(yt,v) for k,v in pp.items()}
        for k,v in pp.items():
            w=bs[k];rows.append(dict(direction=direction,method=k,auroc=auc[k],lo=np.quantile(w[0],.025),hi=np.quantile(w[0],.975),auprc=average_precision_score(yt,v)))
        for pb in ['matched_HVG','full_HVG']:
            for mode in ['unweighted','balanced']:
                for base,plus in [(pb+'_unweighted',pb+'_plus_embedding_'+mode),(pb+'_plus_clinical_'+mode,pb+'_plus_clinical_plus_embedding_'+mode)]:
                    d=bs[plus][0]-bs[base][0];delta.append(dict(direction=direction,contrast=plus+' minus '+base,delta_auc=auc[plus]-auc[base],lo=np.quantile(d,.025),hi=np.quantile(d,.975)))
        preds.append(pd.concat([test['meta'][['donor_id','severe','Site']],pd.DataFrame(pp)],axis=1).assign(direction=direction))
        # Restrict to common observed symptom window across classes in each target (post hoc).
        day=test['meta'].Days_from_onset.to_numpy(float);lo=max(np.nanmin(day[yt==i]) for i in [0,1]);hi=min(np.nanmax(day[yt==i]) for i in [0,1]);mask=(day>=lo)&(day<=hi)
        for k,v in {'CCAS':test['CCAS'],'embedding':pp['embedding_unweighted'],'clinical':pp['clinical_unweighted'],'matched_HVG':pp['matched_HVG_unweighted']}.items():
            timing.append(dict(direction=direction,method=k,days_low=lo,days_high=hi,n=int(mask.sum()),n_severe=int(yt[mask].sum()),auc=roc_auc_score(yt[mask],v[mask])))
    # Site-conditional permutation for source CCAS; preserve case counts within each site.
    rng=np.random.default_rng(20261218); y=a['y'];score=a['CCAS'];sites=a['meta'].Site.to_numpy(); groups=[np.flatnonzero(sites==g) for g in np.unique(sites)]; den=sum(int(y[ix].sum()*(len(ix)-y[ix].sum())) for ix in groups)
    def within(yy):
        return sum(rankdata(score[ix])@yy[ix]-yy[ix].sum()*(yy[ix].sum()+1)/2 for ix in groups)/den
    obs=within(y); sims=[]
    for _ in range(10000):
        yp=y.copy()
        for ix in groups:yp[ix]=rng.permutation(y[ix])
        sims.append(within(yp))
    p=(1+np.sum(np.abs(np.array(sims)-.5)>=abs(obs-.5)-1e-12))/10001
    (out/'site_permutation.json').write_text(json.dumps({'within_site_auc':obs,'p_two_sided':p,'permutations':10000},indent=2))
    pd.DataFrame(rows).to_csv(out/'extended_metrics.csv',index=False);pd.DataFrame(delta).to_csv(out/'extended_deltas.csv',index=False);pd.concat(preds).to_csv(out/'extended_predictions.csv',index=False);pd.DataFrame(timing).to_csv(out/'timing_sensitivity.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);v=p.parse_args();v.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):main(v.root,v.out)
