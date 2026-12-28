from factor558 import EXPECTED,evaluate
from pathlib import Path
import torch as t,numpy as np,json,sys,time
k=int(sys.argv[1]);m=EXPECTED[k];m.pop('idx');meta=json.loads(Path('encoded.json').read_bytes());assert all(m[a]==meta[a] for a in m)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
N=m['n'];cut=200 if k else N
def read(a,n):return t.from_numpy(np.memmap('posterior_'+a+'.bin','<f4','c',shape=(n,32875)))
def gap(a):
 v,i=a.topk(2);return v[...,0]-v[...,1],i[...,0]
p=read('p',N).cuda();dp,ip=gap(p);Q=read('q',m['nq']);g=np.load('eval.npz');y=g['q'];labs=t.from_numpy(g['p']).long();res=[];agreements=[];start=time.time()
ref=np.load('p572.npz');assert np.array_equal(y,ref['y'])
for i,q in enumerate(Q):
 q=q.cuda();_,iq=gap(q);s=q@p.T;cap=((s-q[ip]*dp)/(1-dp)).clamp_min(0);eq=(ip==iq)
 boost=(~eq)&(s>cap);veto=(~eq)&(s<cap)
 vals=t.stack([s,t.where(boost,cap,s),t.where(veto,cap,s),t.where(eq,s,cap)]).cpu()
 rec=evaluate(vals,labs,int(y[i]),cut)[0].numpy()
 res.append(rec);agreements.append([int(eq.sum()),int(boost.sum()),int(veto.sum())])
 if i%3000==0:print(i,time.time()-start,flush=True)
x=np.stack(res);err=abs(x[:,[0,3]]-ref['x'][:,[0,2]]);print('drift',err.mean(),err.max());assert err.max()<1.e-5
np.savez_compressed('p573.npz',x=x,y=y,agree=agreements,check=err.max(),qsha=m['qsha'],psha=m['psha']);print('done',flush=True)
