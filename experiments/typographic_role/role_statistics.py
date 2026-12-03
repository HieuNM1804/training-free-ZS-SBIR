import numpy as np
import torch
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

def rank2(score,truth):
 own=score.gather(1,truth[:,None])
 return 2*(score<own).sum(1)+(score==own).sum(1)-1

def analyze(raw):
 source=raw['object_text'].double();literal=raw['literal_text'].double()
 rendered=raw['rendered'].double();a=rendered@source.T;b=rendered@literal.T
 preference=(b-a).diagonal();nonzero=preference[preference!=0]
 synthetic=dict(count=len(rendered),literal_preferred=int((preference>0).sum()),
  mean_preference=float(preference.mean()),literal_word_top1=float((b.argmax(1)==torch.arange(len(b))).double().mean()),
  p=float(binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue))
 rows=[];evidence={}
 for split,e in raw['splits'].items():
  object_score=e['features'].double()@source.T;literal_score=e['features'].double()@literal.T
  covered=e['truth']>=0;truth=e['truth'][covered];labels=e['labels'][covered]
  obj=object_score[covered];lit=literal_score[covered];winner=obj.argmax(1);wrong=winner!=truth
  pref=(lit-obj).gather(1,winner[:,None]).squeeze(1)
  delta=rank2(obj-lit,truth)-rank2(obj,truth)
  records={}
  for metric in ['wrong_literal_preference','true_percentile_gain']:
   values=[];classes=[]
   for c in labels.unique():
    bad=(labels==c)&wrong;good=(labels==c)&~wrong
    if metric=='wrong_literal_preference':
     if not bool(bad.any() and good.any()):continue
     value=float(pref[bad].mean()-pref[good].mean())
    else:
     if not bool(bad.any()):continue
     value=int(delta[bad].sum())/(int(bad.sum())*1200)
    values.append(value);classes.append(int(c))
   v=np.asarray(values);nonzero=v[v!=0]
   p=binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue if len(nonzero) else 1.
   rows.append(dict(split=split,metric=metric,classes=classes,effects=values,class_macro=float(v.mean()),p_raw=float(p)))
  evidence[split]=dict(object_score=object_score,literal_score=literal_score,truth=e['truth'],labels=e['labels'],rank_delta=delta,wrong=wrong)
 adjusted=multipletests([r['p_raw'] for r in rows],method='holm')[1]
 for r,p in zip(rows,adjusted):r['p_holm']=float(p)
 supported=synthetic['mean_preference']>0 and synthetic['p']<.05 and all(r['class_macro']>0 and r['p_holm']<.05 for r in rows)
 return dict(synthetic=synthetic,results=rows,hypothesis_supported=supported,diagnostic_only=True,full_benchmark=False,deployable=False),evidence
