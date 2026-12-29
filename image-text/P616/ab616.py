import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);meta=json.loads(Path('cache.json').read_text());I=np.arange(83)[k::2];half=t.randperm(49)[:24]
def load(name,dims):
 p=Path(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name][0]
 a=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(len(I),16,*dims,50,512)).cuda();assert (a[...,:49,:].sum(-2)-a[...,49,:]).norm(dim=-1).max()<2e-5
 return a
def leverage(one):
 C=one[:49].double();f=one[49].double();u=t.nn.functional.normalize(f,dim=-1)
 angle=1-t.nn.functional.normalize(f-C,dim=-1)@u
 w=C.norm(dim=1);prob=w/w.sum();perp=C-(C@u)[:,None]*u
 return t.stack([angle.max(),w.max(),prob.square().sum(),angle.sum(),perp.square().sum(),(C@u).min()])
X=load('ref',[2]);stats=t.stack([leverage(v)for v in X.reshape(-1,50,512)]).reshape(len(I),16,2,6)
assert stats.isfinite().all()
np.savez_compressed('ab616.npz',ids=I,stats=stats.cpu().numpy());print('done')
