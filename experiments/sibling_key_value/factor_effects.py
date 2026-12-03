import math
import torch
from scipy.stats import t
from analysis import grouped

def summarize_effects(results,labels,source_ids):
 effects={};summary={};mask=torch.ones(len(labels),dtype=torch.bool)
 for measure in ['ap','margin']:
  f={int(k):v[measure].double() for k,v in results.items() if k.isdigit()}
  values=dict(keys=.5*(f[1]-f[0]+f[3]-f[2]),values=.5*(f[2]-f[0]+f[3]-f[1]),interaction=f[3]-f[1]-f[2]+f[0])
  values['total']=f[3]-f[0];values['values_minus_keys']=values['values']-values['keys']
  assert float((values['keys']+values['values']-values['total']).abs().max())<1e-12
  effects[measure]=values;summary[measure]={}
  for name,value in values.items():
   row=grouped(value,labels,source_ids,mask)
   classes=torch.stack([value[labels==c].mean() for c in labels.unique()])
   radius=float(t.ppf(.975,len(classes)-1)*classes.std(unbiased=True)/math.sqrt(len(classes)))
   row['descriptive_class_t95']=[float(classes.mean())-radius,float(classes.mean())+radius]
   summary[measure][name]=row
 return effects,summary
