import json,math
import numpy as np
import torch
from scipy.stats import rankdata,binomtest,t,spearmanr
from statsmodels.stats.multitest import multipletests

def analyze(output):
 rows=[];per_query={};audit=0.
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  e=torch.load(output/(split+'-evidence.pt'),weights_only=True)
  labels=e['labels'].numpy();native=e['results']['native']['ap'].double().numpy()
  delta=np.stack([e['results']['remove_'+str(h)]['ap'].double().numpy()-native for h in range(12)],1)
  per_query[split]={}
  raw=torch.load(output/(split+'-raw.pt'),weights_only=True)
  bank=torch.load(output.parent/'baseline-k8-sum-branch/package/raw-text-bank.pt',weights_only=True)
  truth=e['truth'];covered=truth>=0;native_ids=e['selection']['native']['ids']
  rival=torch.where(native_ids[:,0]==truth,native_ids[:,1],native_ids[:,0])
  contrast=bank['source'][truth[covered]].double()-bank['source'][rival[covered]].double()
  base_margin=(raw['features']['native'][covered].double()*contrast).sum(-1).numpy()
  margin_delta=np.stack([(raw['features']['remove_'+str(h)][covered].double()*contrast).sum(-1).numpy()-base_margin for h in range(12)],1)
  for signal in ['kk_entropy','cls_entropy','qk_entropy']:
   x=e['observations'][signal].double().numpy()
   a=rankdata(x,axis=1);b=rankdata(delta,axis=1)
   a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
   den=np.sqrt(np.sum(a*a,1)*np.sum(b*b,1));rho=np.zeros(len(x))
   np.divide(np.sum(a*b,1),den,out=rho,where=den>0)
   for i in range(len(x)):
    check=spearmanr(x[i],delta[i]).statistic if den[i]>0 else 0.
    audit=max(audit,abs(float(check)-rho[i]))
   means=np.array([rho[labels==c].mean() for c in np.unique(labels)])
   nonzero=means[means!=0];p=binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue if len(nonzero) else 1.
   radius=t.ppf(.975,len(means)-1)*means.std(ddof=1)/math.sqrt(len(means))
   ma=rankdata(x[covered.numpy()],axis=1);mb=rankdata(margin_delta,axis=1)
   ma-=ma.mean(1,keepdims=True);mb-=mb.mean(1,keepdims=True)
   md=np.sqrt(np.sum(ma*ma,1)*np.sum(mb*mb,1));mr=np.zeros(len(ma))
   np.divide(np.sum(ma*mb,1),md,out=mr,where=md>0)
   ml=labels[covered.numpy()];margin_macro=float(np.mean([mr[ml==c].mean() for c in np.unique(ml)]))
   rows.append(dict(split=split,secondary_margin_class_macro=margin_macro,signal=signal,mean=float(rho.mean()),class_macro=float(means.mean()),
    class_effects=means.tolist(),descriptive_t95=[float(means.mean()-radius),float(means.mean()+radius)],
    zero_rank_queries=int((den==0).sum()),p_raw=float(p)))
   per_query[split][signal]=torch.from_numpy(rho)
 adjusted=multipletests([r['p_raw'] for r in rows],method='holm')[1]
 for row,p in zip(rows,adjusted):row['p_holm']=float(p)
 assert audit<1e-12,audit
 primary=[r for r in rows if r['signal']=='kk_entropy']
 summary=dict(id='head-entropy-utility-v1',tests=9,statistics=rows,independent_spearman_error=audit,
  hypothesis_supported=all(r['class_macro']>0 and r['p_holm']<.05 for r in primary),
  limitation='Deletion is a finite intervention. Entropy utility correlation does not establish a valid multiple-head deletion method. Constant ranks are reported and assigned zero correlation.')
 torch.save(per_query,output/'entropy-correlations.pt')
 (output/'entropy-statistics.json').write_text(json.dumps(summary,indent=2))
 return summary
