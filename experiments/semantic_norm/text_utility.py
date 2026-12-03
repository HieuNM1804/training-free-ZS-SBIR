"""Test a fixed public-text norm signal against archived semantic retrieval utility."""
from pathlib import Path
import hashlib,json,time,torch
from scipy.stats import pearsonr
P=Path('/kaggle/working/clip-rank');O=P/'text-norm-utility-v1'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(x):return float(x.double().mean()) if x.numel() else None
def corr(x,y):
 x,y=x.flatten().double(),y.flatten().double();x=x-x.mean();y=y-y.mean();den=x.norm()*y.norm()
 if den<1e-20:return None
 r=float(x@y/den);assert abs(r-float(pearsonr(x.numpy(),y.numpy()).statistic))<1e-12
 return r
def partial(x,y,w):
 a,b,c=corr(x,y),corr(x,w),corr(y,w)
 if any(v is None for v in [a,b,c]):return None
 return (a-b*c)/((1-b*b)*(1-c*c))**.5
def center_group(x,groups):
 result=x.double().clone()
 for group in groups.unique():
  mask=groups==group;result[mask]-=result[mask].mean()
 return result
def edge_summary(norm,length,edges):
 parent,child=edges.T;delta=norm[parent]-norm[child]
 groups={'all':torch.ones(len(edges),dtype=torch.bool),'equal_length':length[parent]==length[child],
         'parent_shorter':length[parent]<length[child],'parent_longer':length[parent]>length[child]}
 results={}
 for name,mask in groups.items():
  ps=parent[mask];ds=delta[mask];means=[];fractions=[]
  for p in ps.unique():
   val=ds[ps==p];means.append(val.mean());fractions.append((val>0).double().mean())
  results[name]=dict(edges=int(mask.sum()),parents=len(means),parent_minus_child=mean(ds),parent_larger_fraction=mean(ds>0),
                     parent_balanced_difference=mean(torch.stack(means)) if means else None,
                     parent_balanced_larger_fraction=mean(torch.stack(fractions)) if means else None)
 return results

@torch.inference_mode()
def main():
 torch.set_num_threads(2);start=time.time();O.mkdir(exist_ok=True)
 with (O/'run.lock').open('x') as f:f.write(str(__import__('os').getpid()))
 dependency=json.loads((Path(__file__).parent/'text-utility-dependencies.json').read_text())
 for name,h in dependency.items():assert sha(P/name)==h,name
 text=torch.load(P/'semantic-norm-v1/text-evidence.pt',weights_only=True,map_location='cpu')
 structure=json.loads((Path(__file__).parent/'structure.json').read_text());words=text['words'];edges=text['edges']
 assert words==structure['words'] and torch.equal(edges,torch.tensor(structure['edges']))
 controls={};public={};signals={};permutations={}
 for role,obs in text['values'].items():
  norm=obs['norm'].double();length=obs['length'];permutation=torch.arange(601)
  gen=torch.Generator().manual_seed(137)
  for n in length.unique():
   ids=(length==n).nonzero().flatten();permutation[ids]=ids[torch.randperm(len(ids),generator=gen)]
  assert torch.equal(length,length[permutation]) and len(permutation.unique())==601
  public[role]=dict(actual=edge_summary(norm,length,edges),length_permutation=edge_summary(norm[permutation],length,edges))
  signals[role]=dict(actual=1/norm,shuffled=1/norm[permutation]);permutations[role]=permutation
 results={};saved={}
 # Labels/AP enter only this read-only analysis; no query or score is constructed.
 for split in ['sketchy_1','sketchy_2','tuberlin']:
  evidence=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True,map_location='cpu')
  base=torch.load(P/'semantic-norm-v1'/(split+'-evidence.pt'),weights_only=True,map_location='cpu')['sketch']
  assert evidence['paths']==base['paths'] and torch.equal(evidence['ids'],base['ids'])
  assert torch.equal(evidence['truth'],base['truth'])
  ids=evidence['ids'];utility=evidence['impact'].double();posterior=evidence['weights'].double();truth=evidence['truth']
  matches=ids==truth[:,None];present=(truth>=0)&matches.any(-1)
  trank=matches.long().argmax(-1);wrong_rank=matches.logical_not().long().argmax(-1)
  wrong_id=ids.gather(1,wrong_rank[:,None]).squeeze(1)
  rows={};rivals={}
  for role,options in signals.items():
   length=text['values'][role]['length'][ids]
   ulen=center_group(utility,length);wlen=center_group(posterior,length)
   uquery=utility-utility.mean(-1,keepdim=True);wquery=posterior-posterior.mean(-1,keepdim=True)
   rows[role]={}
   for name,global_value in options.items():
    x=global_value[ids];xlen=center_group(x,length);xquery=x-x.mean(-1,keepdim=True)
    rows[role][name]=dict(utility=corr(x,utility),within_length=corr(xlen,ulen),
        partial_posterior_and_length=partial(xlen,ulen,wlen),within_query=corr(xquery,uquery),
        partial_posterior_within_query=partial(xquery,uquery,wquery),by_native_rank=[corr(x[:,j],utility[:,j]) for j in range(8)])
   raw_norm=text['values'][role]['norm'];length_all=text['values'][role]['length']
   delta=raw_norm[truth.clamp_min(0)]-raw_norm[wrong_id]
   same_length=length_all[truth.clamp_min(0)]==length_all[wrong_id]
   rival_groups={'all_present':present,'true_rank1':present&(trank==0),'true_ranks2_8':present&(trank>0),
                 'equal_length_present':present&same_length,'equal_length_true_ranks2_8':present&same_length&(trank>0)}
   rivals[role]={k:dict(count=int(m.sum()),true_minus_wrong_mean=mean(delta[m]),true_lower_norm_fraction=mean(delta[m]<0)) for k,m in rival_groups.items()}
  results[split]=dict(associations=rows,rivals=rivals,posterior_utility=corr(posterior,utility),queries=1024)
  saved[split]=dict(ids=ids,utility=utility,posterior=posterior,truth=truth,paths=evidence['paths'])
  print('RESULT',split,json.dumps(results[split]),flush=True)
 report=dict(id='text-norm-utility-v1',full_benchmark=False,inference_changed=False,training=False,gradients=False,
  public_edges=public,results=results,dependencies=dependency,
  source_sha256={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},seconds=time.time()-start)
 (O/'summary.json').write_text(json.dumps(report,indent=2))
 torch.save(dict(text=text,permutations=permutations,utility=saved),O/'evidence.pt')
 print('PUBLIC',json.dumps(public),flush=True);print('COMPLETE',flush=True)

if __name__=='__main__':main()
