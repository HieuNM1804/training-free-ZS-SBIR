from pathlib import Path
import hashlib,json,math
import numpy as np
import torch
from scipy.stats import t
P=Path('/kaggle/working/clip-rank');O=P/'native-patch-mixing-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
 torch.set_num_threads(2);deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
 records=[];saved={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  path=P/'cls-edge-mask-v1'/(split+'-evidence.pt');assert sha(path)==deps['native'][split]
  e=torch.load(path,map_location='cpu',weights_only=True)
  roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),map_location='cpu',weights_only=True)
  assert e['paths']==roles['paths'] and torch.equal(e['indices'],roles['indices'])
  assert torch.equal(e['truth'],roles['truth'])
  labels=e['labels'];covered=e['truth']>=0
  correct=e['selection']['native']['ids'][:,0]==e['truth']
  arrays={'pair_cosine':e['observations']['native_geometry'][:,:,1].double(),
          'cls_mass':e['observations']['native_cls_mass'].double()}
  cohorts={split:None}
  if split!='tuberlin':
   path=P/'sibling-state-interchange-v1'/(split+'-evidence.pt')
   assert sha(path)==deps['sibling'][split]['-evidence.pt']
   previous=torch.load(path,map_location='cpu',weights_only=True);pairs=previous['pairs']
   bad=pairs[:,2];good=pairs[:,1]
   assert torch.equal(labels[bad],labels[good]) and torch.equal(labels[bad],previous['labels'])
   assert bool((~correct[bad]&correct[good]&covered[bad]&covered[good]).all())
   cohorts[split+'_siblings']=pairs
  saved[split]=dict(arrays=arrays,labels=labels,covered=covered,correct=correct,cohorts=cohorts)
  for cohort,pairs in cohorts.items():
   for metric,values in arrays.items():
    effects=[];classes=[]
    for c in labels.unique():
     if pairs is None:
      wrong=(labels==c)&covered&~correct;right=(labels==c)&covered&correct
      if not bool(wrong.any() and right.any()):continue
      delta=values[wrong].mean(0)-values[right].mean(0)
     else:
      selected=labels[pairs[:,1]]==c
      if not bool(selected.any()):continue
      delta=(values[pairs[selected,2]]-values[pairs[selected,1]]).mean(0)
     classes.append(int(c));effects.append(delta)
    matrix=torch.stack(effects)
    for layer in range(12):
     v=matrix[:,layer];n=int((v!=0).sum());k=int((v>0).sum());tail=min(k,n-k)
     probability=min(1.,2*sum(math.comb(n,j) for j in range(tail+1))/2**n)
     mean=float(v.mean());radius=float(t.ppf(.975,len(v)-1)*v.std()/math.sqrt(len(v)))
     records.append(dict(cohort=cohort,metric=metric,layer=layer,classes=classes,effects=v.tolist(),mean=mean,p_raw=probability,t95=[mean-radius,mean+radius]))
 assert len(records)==120
 previous=0.
 for rank,index in enumerate(sorted(range(120),key=lambda i:records[i]['p_raw'])):
  previous=max(previous,min(1.,(120-rank)*records[index]['p_raw']));records[index]['p_holm']=previous
 torch.save(saved,O/'evidence.pt')
 (O/'results.json').write_text(json.dumps(records,indent=2))
 print('COMPLETE',len(records),flush=True)
if __name__=='__main__':main()
