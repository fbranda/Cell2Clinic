from pathlib import Path
import zipfile,io,json,argparse
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_auc_score,roc_curve
from scipy.stats import spearmanr
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':11,'axes.titleweight':'bold','figure.dpi':130,'savefig.dpi':400,'svg.fonttype':'none','pdf.fonttype':42})
BLUE='#2166ac'; ORANGE='#b35806'; GREY='#697681'; GREEN='#16827a'; BLACK='#202932'
def read(z,n):return z.read(next(x for x in z.namelist() if x.endswith('/'+n) or x==n))
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def load(path):
    with zipfile.ZipFile(path) as z:
        return pd.read_csv(io.BytesIO(read(z,'patient_scores.csv'))),dict(np.load(io.BytesIO(read(z,'embeddings.npz')))),json.loads(read(z,'metrics.json'))
def save(fig,n,out):
    for ext in ['png','svg','pdf']:
        fig.savefig(out/f'Figure_{n}.{ext}',bbox_inches='tight',facecolor='white',pad_inches=.12)
    plt.close(fig)
def mark(ax,s):ax.text(-.11,1.10,s,transform=ax.transAxes,fontweight='bold',fontsize=12,va='top')
def main(root,out,results):
    out.mkdir(parents=True,exist_ok=True)
    sp,se,sm=load(root/'Cell2Clinic_pilot38_results.zip');cp,ce,cm=load(root/'Cell2Clinic_COMBAT_results.zip')
    met=pd.read_csv(results/'metrics.csv');pred=pd.read_csv(results/'predictions.csv');deltas=pd.read_csv(results/'extended_deltas.csv');tim=pd.read_csv(results/'timing_sensitivity.csv');ext=pd.read_csv(results/'extended_metrics.csv')
    # Figure 1: cohort and study design, not an observed causal graph.
    fig,ax=plt.subplots(figsize=(8,5.1)); ax.set(xlim=(0,12),ylim=(0,8));ax.axis('off')
    def box(x,y,w,h,title,body,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.12',fc='white',ec=color,lw=1.5))
        ax.text(x+w/2,y+h-.23,title,ha='center',va='top',weight='bold',fontsize=10,color=color)
        ax.text(x+w/2,y+h-.62,body,ha='center',va='top',fontsize=9,linespacing=1.45)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=GREY,lw=1.2))
    box(.2,6.1,5.6,1.45,'Stephenson (development)','38 donors: 21 mild / 17 severe\n5,370 sampled; 223,013 available cells',BLUE)
    box(6.2,6.1,5.6,1.45,'COMBAT (replication)','35 donors: 17 mild / 18 critical\n4,530 sampled; 203,170 available cells',GREEN)
    ax.plot([3,3,9,9],[6.06,5.75,5.75,6.06],color=GREY,lw=1.1);arrow((3,5.75),(3,5.45));arrow((9,5.75),(9,5.45));ax.text(6,5.83,'Both cohorts',ha='center',va='bottom',fontsize=8,color=GREY)
    box(.2,3.8,5.6,1.55,'Frozen biomedical encoder','Canonical gene serialization → 768-d vectors\nEqual-weight cell-type aggregation',BLUE)
    box(6.2,3.8,5.6,1.55,'Conventional representations','Matched / full pseudobulk, cell composition\nClinical covariates; shared Ensembl IDs',GREEN)
    ax.plot([3,3,9,9],[3.75,3.35,3.35,3.75],color=GREY,lw=1.1);arrow((2,3.35),(2,3.1));arrow((6,3.35),(6,3.1));arrow((10,3.35),(10,3.1));ax.plot([2,10],[3.35,3.35],color=GREY,lw=1.1)
    box(.2,1.55,3.6,1.45,'Semantic alignment','Fixed severe − mild contrast\n25 paired prompt contrasts',ORANGE)
    box(4.2,1.55,3.6,1.45,'Supervised recovery','Source-only linear probes\nReciprocal cohort transfer',BLUE)
    box(8.2,1.55,3.6,1.45,'Incremental value','Paired comparison with\nstrong expression baselines',GREEN)
    ax.text(6,.65,'Unit of evaluation: donor  •  no target-label fitting  •  retrospective severity discrimination',ha='center',fontsize=9,color=BLACK)
    save(fig,1,out)
    # Figure 2 severity score and control forest + patient score scatter
    fig,axs=plt.subplots(1,2,figsize=(8,3.4),gridspec_kw={'width_ratios':[1.15,1]}); ax=axs[0]; rng=np.random.default_rng(42)
    for i,(p,c) in enumerate([(sp,BLUE),(cp,GREEN)]):
        for j in [0,1]:
            v=p.severity_score[p.severe==j];xx=i*3+j+rng.uniform(-.13,.13,len(v));ax.scatter(xx,v,s=17,color=c,alpha=.72,edgecolor='white',linewidth=.3);ax.plot([i*3+j-.2,i*3+j+.2],[np.median(v)]*2,color=BLACK,lw=2)
    ax.set_xticks([0,1,3,4],['Mild','Severe','Mild','Critical']);ax.set_ylabel('Original CCAS');ax.axhline(0,color=GREY,lw=.7,ls=':');ax.set_title('Patient-level scores');ax.text(.5,-.21,'Stephenson',transform=ax.get_xaxis_transform(),ha='center',color=BLUE);ax.text(3.5,-.21,'COMBAT',transform=ax.get_xaxis_transform(),ha='center',color=GREEN);mark(ax,'a')
    ax=axs[1]; labels=[]
    for i,(m,co) in enumerate([(sm,'Stephenson'),(cm,'COMBAT')]):
        for j,k in enumerate(['severity_score','negative_control_score']):
            v=m[k]; y=3-i-2*j; c=ORANGE if j==0 else GREY; a=v['auroc'];l,h=v['auroc_ci95'];ax.errorbar(a,y,xerr=[[a-l],[h-a]],fmt='o',color=c,capsize=3);labels.append((y,co+(' · CCAS' if j==0 else ' · control')))
    ax.set_yticks([x[0] for x in sorted(labels)], [x[1] for x in sorted(labels)]);ax.set_xlim(0,1);ax.axvline(.5,ls='--',color=GREY,lw=1);ax.set_xlabel('AUROC (95% bootstrap CI)');ax.set_title('Direction of discrimination');mark(ax,'b');fig.subplots_adjust(wspace=.65,bottom=.22);save(fig,2,out)
    # Figure 3 prompt contrast table derived from stored text embeddings
    with zipfile.ZipFile(root/'Cell2Clinic_semantic_results.zip') as z:
        prompts=pd.read_csv(io.BytesIO(read(z,'prompts.csv')));pe=dict(np.load(io.BytesIO(read(z,'prompt_embeddings.npz'))))
    assert np.array_equal(pe['prompt_ids'],prompts.prompt_id)
    rows=[]
    for mode in ['no_prefix','search_query']:
        u=unit(pe[mode].astype(float))
        for cid,g in prompts.dropna(subset=['contrast_id']).groupby('contrast_id'):
            h=g.index[g.side=='severe'][0];l=g.index[g.side=='mild'][0]
            for cohort,p,e in [('Stephenson',sp,se),('COMBAT',cp,ce)]:
                rows.append(dict(mode=mode,contrast_id=cid,category=g.category.iloc[0],cohort=cohort,auroc=roc_auc_score(p.severe,e['patient']@(u[h]-u[l]))))
    pr=pd.DataFrame(rows);pr.to_csv(results/'prompt_contrast_metrics.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(8,4.0),sharey=True); cats={'clinical':BLUE,'physiology':ORANGE,'support':GREEN}
    for i,mode in enumerate(['no_prefix','search_query']):
        ax=axs[i];p=pr[pr['mode']==mode].pivot(index=['contrast_id','category'],columns='cohort',values='auroc').reset_index()
        for k,c in cats.items():
            q=p[p.category==k];ax.scatter(q.Stephenson,q.COMBAT,c=c,s=29,alpha=.8,label=k.capitalize(),edgecolor='white',lw=.3)
        ax.axvline(.5,c=GREY,ls=':',lw=1);ax.axhline(.5,c=GREY,ls=':',lw=1);ax.plot([.1,.8],[.1,.8],ls='--',lw=.7,c=GREY);ax.set(xlim=(.1,.8),ylim=(.1,.8),xlabel='Stephenson AUROC',title=['No prefix','SearchQuery'][i]);ax.text(.12,.76,'ρ = %.2f'%spearmanr(p.Stephenson,p.COMBAT).statistic,fontsize=9);mark(ax,'ab'[i])
    axs[0].set_ylabel('COMBAT AUROC');axs[1].legend(loc='lower right',frameon=False,fontsize=8);fig.tight_layout(w_pad=2);save(fig,3,out)
    # Figure 4 cosine and eigenspectrum
    fig,axs=plt.subplots(1,2,figsize=(8,3.2));
    for p,e,c,name in [(sp,se,BLUE,'Stephenson'),(cp,ce,GREEN,'COMBAT')]:
        x=unit(e['patient'].astype(float));sim=(x@x.T)[np.triu_indices(len(x),1)];axs[0].hist(sim,bins=np.linspace(.90,1,31),density=True,alpha=.45,color=c,label=name);v=np.linalg.svd(x-x.mean(0),compute_uv=False)**2;v=v/v.sum();axs[1].plot(np.arange(1,21),v[:20],marker='o',ms=3,color=c,label=name)
    axs[0].set(xlabel='Pairwise patient cosine',ylabel='Density',title='Representation concentration');axs[0].legend(frameon=False,fontsize=8);axs[1].set(xlabel='Centered component rank',ylabel='Fraction of variance',title='Centered spectrum');axs[1].legend(frameon=False,fontsize=8);mark(axs[0],'a');mark(axs[1],'b');fig.tight_layout();save(fig,4,out)
    # Figure 5 ROC curves + compression transfer computed from actual embeddings
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    fig,axs=plt.subplots(1,3,figsize=(10,3.25));dimrows=[]
    for i,direction in enumerate(['Stephenson_to_COMBAT','COMBAT_to_Stephenson']):
        ax=axs[i];q=pred[pred.direction==direction];
        for k,c,lab in [('CCAS',ORANGE,'CCAS'),('embedding_native',BLUE,'Embedding'),('matched_pooled_hvg_direct',GREEN,'Matched HVG')]:
            f,t,_=roc_curve(q.severe,q[k]);ax.plot(f,t,c=c,lw=1.5,label=f'{lab} ({roc_auc_score(q.severe,q[k]):.3f})')
        ax.plot([0,1],[0,1],c=GREY,ls=':',lw=1);ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False-positive rate',title=['Stephenson → COMBAT','COMBAT → Stephenson'][i]);ax.legend(loc='lower right',frameon=False,fontsize=7);mark(ax,'ab'[i])
        a,b,ap,bp=(se,ce,sp,cp) if i==0 else (ce,se,cp,sp)
        for dim in [256,512,768]:
            x=unit(a['patient'][:,:dim].astype(float));y=unit(b['patient'][:,:dim].astype(float));m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=5000)).fit(x,ap.severe);dimrows.append(dict(direction=direction,dim=dim,auroc=roc_auc_score(bp.severe,m.decision_function(y))))
    axs[0].set_ylabel('True-positive rate');ax=axs[2];dd=pd.DataFrame(dimrows);dd.to_csv(results/'compression_transfer.csv',index=False)
    for d,c,l in [('Stephenson_to_COMBAT',BLUE,'S → C'),('COMBAT_to_Stephenson',GREEN,'C → S')]:
        q=dd[dd.direction==d];ax.plot(q.dim,q.auroc,c=c,marker='o',label=l)
    ax.set(xlabel='Embedding dimensions',ylabel='AUROC',title='Truncation sensitivity',ylim=(.5,1),xticks=[256,512,768]);ax.legend(frameon=False,fontsize=8);mark(ax,'c');fig.tight_layout();save(fig,5,out)
    # Figure 6 forest baseline comparison
    methods=[('clinical','Clinical'),('full_composition','Full composition'),('matched_pooled','Matched PB / PCA'),('full_pooled','Full PB / PCA'),('matched_pooled_hvg_direct','Matched PB / HVG'),('full_pooled_hvg_direct','Full PB / HVG'),('embedding_native','Native embedding'),('embedding_harmonized','Harmonized embedding')]
    fig,axs=plt.subplots(1,2,figsize=(8.5,4.4),sharey=True)
    for i,d in enumerate(['Stephenson_to_COMBAT','COMBAT_to_Stephenson']):
        ax=axs[i];q=met[met.direction==d].set_index('method');
        for j,(k,l) in enumerate(methods):
            v=q.loc[k];c=BLUE if k.startswith('embedding') else GREEN if 'hvg' in k else GREY;ax.errorbar(v.auroc,j,xerr=[[v.auroc-v.ci_low],[v.ci_high-v.auroc]],fmt='o',color=c,capsize=3)
        ax.set(yticks=np.arange(len(methods)),yticklabels=[l for k,l in methods],xlim=(.25,1.025),xlabel='AUROC (95% CI)',title=['Stephenson → COMBAT','COMBAT → Stephenson'][i]);ax.axvline(.5,color=GREY,ls=':',lw=1);mark(ax,'ab'[i])
    axs[0].invert_yaxis();fig.tight_layout();save(fig,6,out)
    # Figure 7 incremental + timing sensitivity
    fig,axs=plt.subplots(1,2,figsize=(9,4),gridspec_kw={'width_ratios':[1.2,1]});ax=axs[0]
    names=[('matched_HVG_plus_embedding_unweighted','Matched HVG'),('matched_HVG_plus_embedding_balanced','Matched HVG (balanced)'),('full_HVG_plus_embedding_unweighted','Full HVG'),('full_HVG_plus_embedding_balanced','Full HVG (balanced)')]
    for i,d in enumerate(['Stephenson_to_COMBAT','COMBAT_to_Stephenson']):
        q=deltas[deltas.direction==d];
        for j,(k,l) in enumerate(names):
            r=q[q.contrast.str.startswith(k+' minus ')].iloc[0];x=r.delta_auc;ax.errorbar(x,j+(-.1 if i==0 else .1),xerr=[[x-r.lo],[r.hi-x]],fmt='o',color=[BLUE,GREEN][i],capsize=2,label=['S → C','C → S'][i] if j==0 else None)
    ax.axvline(0,c=GREY,ls='--',lw=1);ax.set(yticks=range(4),yticklabels=[l for k,l in names],xlabel='ΔAUROC after adding embedding',title='Incremental value');ax.invert_yaxis();ax.legend(frameon=False,fontsize=8,loc='lower right');mark(ax,'a')
    ax=axs[1];names=['CCAS','embedding','matched_HVG'];
    for i,d in enumerate(['Stephenson_to_COMBAT','COMBAT_to_Stephenson']):
        q=tim[tim.direction==d].set_index('method');v=ext[ext.direction==d].set_index('method');m=met[met.direction==d].set_index('method');
        for j,k in enumerate(names):
            a=m.loc['CCAS','auroc'] if k=='CCAS' else v.loc[k+'_unweighted','auroc'];b=q.loc[k,'auc'];yy=j+(-.11 if i==0 else .11);c=[BLUE,GREEN][i];ax.plot([a,b],[yy,yy],c=c,lw=1);ax.scatter(a,yy,facecolor='white',edgecolor=c,s=32);ax.scatter(b,yy,c=c,s=27)
    ax.set(yticks=range(3),yticklabels=['CCAS','Embedding','Matched HVG'],xlim=(.1,1.02),xlabel='AUROC',title='Common symptom-time window');ax.invert_yaxis();ax.axvline(.5,c=GREY,ls=':',lw=1);ax.text(.02,-.24,'Open: all; filled: restricted',transform=ax.transAxes,fontsize=8);mark(ax,'b');fig.tight_layout(w_pad=3);save(fig,7,out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--results',type=Path,required=True);a=p.parse_args();main(a.root,a.out,a.results)
