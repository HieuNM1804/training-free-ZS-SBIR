from factor558 import EXPECTED,evaluate
from pathlib import Path
import torch as t,numpy as np,json,sys,time
k=int(sys.argv[1]);m=EXPECTED[k];m.pop('idx');meta=json.loads(Path('encoded.json').read_bytes());assert all(m[a]==meta[a] for a in m)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
N=m['n'];cut=200 if k else N
def read(a,n):return t.from_numpy(np.memmap('posterior_'+a+'.bin','<f4','c',shape=(n,32875)))
def gap(a):
 v,i=a.topk(2);return v[...,0]-v[...,1],i[...,0]
p=read('p',N).cuda();dp,ip=gap(p);Q=read('q',m['nq']);g=np.load('eval.npz');y=g['q'];labs=t.from_numpy(g['p']).long();res=[];err=[];start=time.time()
for i,q in enumerate(Q):
 q=q.cuda();dq,iq=gap(q);s=q@p.T;cross=(ip==iq)*dp*dq
 u=s-p[:,iq]*dq;v=s-q[ip]*dp
 vals=t.stack([s,u,v,u+v-s+cross,s-cross]);out=vals.clamp_min(0).cpu()
 if i in (0,len(y)-1):
  J=t.arange(0,N,41,device='cuda');a=q.clone();a[iq]-=dq;b=p[J].clone();b[t.arange(len(J)),ip[J]]-=dp[J]
  z=t.stack([q@p[J].T,a@p[J].T,q@b.T,a@b.T,a@p[J].T+(q-a)@b.T]);e=(vals[:,J]-z).abs().max().item();assert e<2e-5;err.append(e)
 res.append(evaluate(out,labs,int(y[i]),cut)[0].numpy())
 if i%2000==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p566.npz',x=res,y=y,check=err,qsha=m['qsha'],psha=m['psha']);print('done',flush=True)
