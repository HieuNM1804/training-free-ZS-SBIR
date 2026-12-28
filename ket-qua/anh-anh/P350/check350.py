import sys,os,json,hashlib,subprocess as sp
from pathlib import Path
import numpy as np
from experiments.one_sketch.evaluate import INPUT,pixels,data,torch
from tf_sbir import metrics
k=int(sys.argv[1]);names=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)])
ps,qs=[sorted(map(Path,data.collect_paths(INPUT,names,u)[0]))for u in ('photo','sketch')]
torch.set_num_threads(1);root=Path(__file__).resolve().parent
rng=np.random.default_rng(42);idx=rng.choice(len(ps),240,replace=False);A=0;B=len(qs)//2
lab=names.index(qs[A].parent.name);labs=torch.tensor([names.index(ps[j].parent.name)for j in idx]);assert labs[:200].sum()>0 and labs[:200].eq(lab).any()
def run(mod,order,qids):
 n=24;total=len(order);assert total%8==0
 out=[]
 with sp.Popen([sys.executable,'-Bu','-m','experiments.one_sketch.'+mod,str(total),str(len(qids)),'90','48'],cwd=root,stdin=sp.PIPE,stdout=sp.PIPE) as p:
  meta=json.loads(p.stdout.readline());assert 'openat' in meta['denied']
  for i in order:p.stdin.write(pixels(ps[idx[i]]).tobytes())
  def single(a):
   if a.shape!=(1,224,224,3):raise ValueError('single sketch only')
   p.stdin.write(a.tobytes());p.stdin.flush();raw=p.stdout.read(n*total*4)
   if n==24:assert len(p.stdout.read(3120))==3120
   return np.frombuffer(raw,dtype='<f4').reshape(n,total).copy()[:,np.argsort(order)]
  try:single(np.stack([pixels(qs[i]) for i in [A,B]]));raise AssertionError()
  except ValueError:pass
  for i in qids:out.append(single(pixels(qs[i])[None]))
  assert p.wait()==0
 return out
def compare(x,y):
 def scores(x):return ((torch.tensor(x)+1)*.5).clamp(torch.finfo(torch.float32).eps,1.)
 def ap(x):return metrics.evaluate_batch([(torch.tensor(s),lab)for s in x],labs[:x.shape[1]],200,200)[:,0]
 a,b=scores(x),scores(y);ia=a.topk(200).indices;ib=b.topk(200).indices
 dm=np.max(np.abs(x-y));return dict(diff=float(dm),rank=int((ia!=ib).sum()),sets=int((ia.sort().values!=ib.sort().values).any(1).sum()),ap=float((ap(x)-ap(y)).abs().max()),tol=bool(dm<=1e-5))
res=dict(A=A,B=B,gallery=idx.tolist(),q_shape=[1,224,224,3],guard='two rejected in evaluator wrapper',tolerance=1e-5)
for mod in ['route350']:
 a,b,c=run(mod,np.arange(240),[A,B,A]);d,e=run(mod,np.arange(240),[B,A]);f,=run(mod,rng.permutation(240),[A]);g,=run(mod,rng.permutation(200),[A]);h,=run(mod,np.arange(240),[A]);res[mod]=dict(aba=compare(a,c),ba=compare(a,e),restart=compare(a,h),permuted=compare(a,f),subset=compare(a[:,:200],g));print(res[mod],flush=True)
Path('checks350.json').write_text(json.dumps(res))





