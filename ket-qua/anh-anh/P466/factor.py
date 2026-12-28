import torch as t,numpy as np,sys,json,time
from pathlib import Path
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);z=np.load('eval.npz');r=np.load('p462.npz');m=json.loads(Path('encoded.json').read_text());n=m['nq'];N=m['n'];V=32875
assert all(m[f]==r[f]for f in ['psha','qsha','gallery']) and m['beta']==90
Y=z['q'];G=z['p'];W=z['w'];ids=np.unique(W[W>=0]);c0=r['x'][:,0].astype(int);sel=np.flatnonzero((W[Y]>=0)&(W[G[c0]]>=0));assert len(sel)==[12143,9778][k]
P=t.tensor(np.memmap('posterior_p.bin','<f4','r',shape=(N,V)),dtype=t.float64,device='cuda');Q=np.memmap('posterior_q.bin','<f4','r',shape=(n,V));g=t.tensor(G,device='cuda');out=[];errors=[];eps=1e-12;start=time.time()
u32=2.**-24
gamma=lambda m:m*u32/(1-m*u32)
err=gamma(V+8);errap=gamma((200 if k else N)+8)
assert P.min()>=0 and Q.min()>=0
F=P.float()
for i in range(0,len(sel),128):
 ix=sel[i:i+128];q=t.tensor(Q[ix],dtype=t.float64,device='cuda');same=g==t.tensor(Y[ix,None],device='cuda');j=t.arange(len(ix),device='cuda');v=t.tensor(c0[ix],device='cuda');a=W[Y[ix]];c=W[G[c0[ix]]];assert (a!=c).all()
 d=q@P.T;pc=P[:,a].T;diff=pc-P[:,c].T;qa=q[j,a,None];qc=q[j,c,None];A=d+qc*diff;C=d-qa*diff;extra=d+q.amax(1,keepdim=True)*pc
 cut=200 if k else N
 def ap(x):
  hit=same.gather(1,x.topk(cut,sorted=True).indices).double()
  return ((hit.cumsum(1)/t.arange(1,cut+1,device=q.device))*hit).sum(1)/hit.sum(1).clamp_min(1)
 npos=same.sum(1);K=int(npos.max());rr=t.arange(1,K+1,device=q.device)[None];valid=rr<=npos[:,None]
 def count(neg,pos):
  ns=t.sort(neg.masked_fill(same,-t.inf),1).values
  ps=pos.masked_fill(~same,-t.inf).topk(K).values
  return N-t.searchsorted(ns,ps.contiguous(),right=True)
 def ub(lo,hi):
  lo,hi=lo*(1-err)-2**-22,hi*(1+err)+2**-22
  b=count(lo,hi+eps);prec=rr.double()/(rr+b)
  if not k:return (prec*valid).sum(1)/npos
  B=count(hi,lo-eps);hmin=((rr+B<=cut)&valid).sum(1,keepdim=True);hmax=((rr+b<=cut)&valid).sum(1,keepdim=True)
  return (prec.cumsum(1)/rr).masked_fill((rr<hmin)|(rr>hmax),0).amax(1)
 x0=C;upper=t.zeros(len(ix),device=q.device,dtype=q.dtype)
 for s in range(1,17):
  x1=C+(A-C)*(s/16);u=ub(t.minimum(x0,x1),t.maximum(x0,x1));upper=t.maximum(upper,u);x0=x1
 def kd(x):
  score=((x.float()@F.T+1)*.5).clamp(t.finfo(t.float32).eps,1.)
  return ap(score)
 ends=[kd(q)]
 for h in [a,c]:
  r0=q.clone();r0[j,a]=0;r0[j,c]=0;r0[j,h]=(qa+qc).flatten();ends.append(kd(r0))
 bound=upper*(1+errap)
 scores=t.stack([*ends,upper,bound],1);assert (scores[:,:3].max(1).values<=bound+eps).all()
 out.append(scores.cpu().numpy())
 if i%2048==0:print(i,len(sel),time.time()-start)
np.savez_compressed('p466.npz',x=np.concatenate(out),sel=sel,qsha=m['qsha'],psha=m['psha'],gallery=m['gallery']);print('done',len(sel),time.time()-start)
