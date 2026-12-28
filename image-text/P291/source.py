"""Offline, label-aware counterfactual. Not a retrieval method."""
import sys,time,hashlib,json,numpy as np,torch as t
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tf_sbir import metrics
t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.set_grad_enabled(False)
meta=json.loads(Path('encoded.json').read_text()); data=np.load('eval.npz');w=t.from_numpy(data['w']).long().cuda();y=t.from_numpy(data['q']).long();labels=t.from_numpy(data['p']).long();k=int(sys.argv[1]);nq=len(y);n=len(labels);cut=200 if k else n
assert meta['nq']==nq and n==meta['n']
start=time.time();ranks={};stats={}
def prep(s,cls):
 a=t.from_numpy(np.fromfile('posterior_'+s+'.bin','<f4').reshape(len(cls),32875)).cuda()
 assert (a>=0).all() and (a.sum(1)-1).abs().max()<1e-5
 v=t.nn.functional.pad(a,(0,len(w)));true=w[cls.cuda()];oov=true<0;true=t.where(oov,32875+cls.cuda(),true)
 idx=a.topk(5,1).indices;hit=idx==true[:,None];bad=~hit[:,0];miss=~hit.any(1);ranks[s]=[int(len(cls)),int(oov.sum()),int((~bad).sum()),int((~miss).sum())];print(s,ranks[s],flush=True)
 return v,idx,true,bad,miss,oov
Q=prep('q',y);P=prep('p',labels)
def swap(z,r,mode):
 v,idx,c,bad,miss,oov=z; use=(miss if 'miss' in mode else bad).clone()
 if 'fixed' in mode:use&=~oov
 i=use.nonzero().flatten();dst=idx[i,r[i]];src=c[i];u=v.clone();u[i,dst]=v[i,src];u[i,src]=v[i,dst]
 assert (u.sum(1)-1).abs().max()<1.e-5 and t.equal(u[i,src],v[i,dst])
 assert t.equal(u[:30].sort().values,v[:30].sort().values)
 return u
"""Evaluation only. No additional features computed or provided to any worker."""
from collections import defaultdict
from experiments.one_sketch.evaluate import data,INPUT
names=meta['names']; assert sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)])==names
paths=[]
for typ,key in [('photo','psha'),('sketch','qsha')]:
 files=sorted(map(Path,data.collect_paths(INPUT,names,typ)[0]));paths.append(files)
 assert hashlib.sha256('\n'.join(p.relative_to(INPUT).as_posix() for p in files).encode()).hexdigest()==meta[key]
ps,qs=paths
ix=defaultdict(list)
for i,p in enumerate(ps):ix[(p.parent.name,p.stem)].append(i)
def source(p):
 a=ix.get((p.parent.name,p.stem.rsplit('-',1)[0]),[])
 return a[0] if len(a)==1 else -1
src=t.tensor(list(map(source,qs)))
print('matches',int((src>=0).sum()),len(src));assert (labels[src[src>=0]]==y[src>=0]).all()
def evaluate(q):
 out=[]
 for lo in range(0,nq,512):
  sl=slice(lo,lo+512);v=((q[sl]@P[0].T).cpu()+1)*.5;i=src[sl];a=v[t.arange(len(v)),i,None];b=labels[None]==y[sl,None]
  h=((v>a)&b).sum(1);eq=((v==a)&b).sum(1);pct=1-(h+.5*(eq-1))/(b.sum(1)-1)
  out.append(t.stack([pct,h,eq],1).numpy())
 return np.vstack(out)
vals=[evaluate(Q[0])]
for seed in range(42,47):
 rq=t.tensor(np.random.default_rng(seed).integers(5,size=nq),device='cuda');vals.append(evaluate(swap(Q,rq,'fixed')))
z=np.load('rank289.npz');print(z.files)
np.savez_compressed('source291.npz',x=np.stack(vals,1),src=src.numpy(),y=y.numpy(),q=z['q'],p=z['p'])
print('done')

