from pathlib import Path
import hashlib,json
import torch
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
P=Path('/kaggle/working/clip-rank');O=P/'head-concept-stability-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def percentile(scores,truth):
 value=scores.gather(1,truth[:,None])
 return 2*(scores<value).sum(1)+(scores==value).sum(1)-1
def main():
 torch.set_num_threads(2);deps=json.loads((Path(__file__).parent/'dependencies.json').read_text())
 bank=torch.load(P/'baseline-k8-sum-branch/package/raw-text-bank.pt',map_location='cpu',weights_only=True)['source'].double()
 reports=[];per_query={}
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  root=P/'head-entropy-utility-v1';paths=[root/(split+s) for s in ['-evidence.pt','-raw.pt']]
  assert sha(paths[0])==deps[split]['evidence'] and sha(paths[1])==deps[split]['raw']
  e=torch.load(paths[0],map_location='cpu',weights_only=True);raw=torch.load(paths[1],map_location='cpu',weights_only=True)
  logits=torch.stack([raw['features'][n].double()@bank.T for n in ['native']+['remove_'+str(h) for h in range(12)]])
  top,ids=logits.topk(2,dim=-1);competitor=top[:,:,:1].expand_as(logits).clone()
  competitor.scatter_(2,ids[:,:,:1],top[:,:,1:2]);stable=(logits-competitor).min(0).values
  covered=e['truth']>=0;truth=e['truth'][covered];labels=e['labels'][covered]
  original=logits[0,covered];robust=stable[covered];wrong=original.argmax(1)!=truth
  rank_delta=percentile(robust,truth)-percentile(original,truth)
  change=rank_delta.double()/1200
  distance=(original-original.gather(1,truth[:,None])).abs();distance.scatter_(1,truth[:,None],float('inf'))
  distance.scatter_(1,original.argmax(1)[:,None],float('inf'));matched=distance.argmin(1)
  margin=robust.gather(1,truth[:,None]).squeeze(1)-robust.gather(1,matched[:,None]).squeeze(1)
  for metric,numerator,denominator in [('percentile_gain',rank_delta,1200),('matched_win',2*(margin>0).long()+(margin==0).long()-1,2)]:
   means=torch.stack([numerator[wrong&(labels==c)].sum().double()/(int((wrong&(labels==c)).sum())*denominator) for c in labels[wrong].unique()]);nonzero=means[means!=0]
   prob=binomtest(int((nonzero>0).sum()),len(nonzero),.5).pvalue if len(nonzero) else 1.
   reports.append(dict(split=split,metric=metric,class_macro=float(means.mean()),class_effects=means.tolist(),p_raw=prob))
  per_query[split]=dict(logits=logits,stable=stable,truth=e['truth'],labels=e['labels'],change=change,wrong=wrong,matched=matched,margin=margin)
 adjusted=multipletests([r['p_raw'] for r in reports],method='holm')[1]
 for r,p in zip(reports,adjusted):r['p_holm']=float(p)
 torch.save(per_query,O/'raw.pt');(O/'results.json').write_text(json.dumps(reports,indent=2));print('COMPLETE',reports,flush=True)
if __name__=='__main__':main()
