import torch as t,numpy as np,sys,json,time
from pathlib import Path
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);z=np.load('eval.npz');r=np.load('p462.npz');m=json.loads(Path('encoded.json').read_text());n=m['nq'];N=m['n'];V=32875
assert all(m[f]==r[f]for f in ['psha','qsha','gallery']) and m['beta']==90
Y=z['q'];G=z['p'];W=z['w'];ids=np.unique(W[W>=0]);c0=r['x'][:,0].astype(int);sel=np.flatnonzero((r['x'][:,2]==0)&(W[Y]>=0)&(W[G[c0]]>=0));assert len(sel)==[2903,3128][k]
P=t.tensor(np.memmap('posterior_p.bin','<f4','r',shape=(N,V)),dtype=t.float64,device='cuda');Q=np.memmap('posterior_q.bin','<f4','r',shape=(n,V));g=t.tensor(G,device='cuda');out=[];errors=[];eps=1e-12;start=time.time()
for i in range(0,len(sel),128):
 ix=sel[i:i+128];q=t.tensor(Q[ix],dtype=t.float64,device='cuda');same=g==t.tensor(Y[ix,None],device='cuda');j=t.arange(len(ix),device='cuda');v=t.tensor(c0[ix],device='cuda');a=W[Y[ix]];c=W[G[c0[ix]]];assert (a!=c).all()
 d=q@P.T;pc=P[:,a].T;diff=pc-P[:,c].T;qa=q[j,a,None];qc=q[j,c,None];A=d+qc*diff;C=d-qa*diff;extra=d+q.amax(1,keepdim=True)*pc
 def gap(x):return x-x.masked_fill(~same,-t.inf).amax(1,keepdim=True)
 def need(x):
  gain=pc-pc[j,v,None];deficit=x[j,v,None]-x
  req=t.where(same&(gain>0),deficit/gain,t.inf).amin(1)
  return t.where(gap(x)[j,v]<=0,0.,req)
 def margin(x):return x.masked_fill(~same,-t.inf).amax(1)-x.masked_fill(same,-t.inf).amax(1)
 raw=need(d);best=t.minimum(need(A),need(C));assert (best<=raw+1e-10).all()
 for h in (0.,.5,1.):
  m0=h*A+(1-h)*C;assert (best<=need(m0)+1e-10).all()
 fixed=extra[j,v] - extra.masked_fill(~same,-t.inf).amax(1)
 assert ((fixed<0)==(raw<q.amax(1))).all()
 out.append(t.stack([raw,best,margin(extra),margin(d),gap(A)[j,v],gap(C)[j,v],fixed],1).cpu().numpy())
 if i%512==0:print(i,time.time()-start)
np.savez_compressed('p464m.npz',x=np.concatenate(out),sel=sel,rival=c0[sel],qsha=m['qsha'],psha=m['psha'],gallery=m['gallery']);print('done',len(sel),time.time()-start)
