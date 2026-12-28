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
 ga=gap(A);gc=gap(C);ge=gap(extra);orig=gap(d);cert=t.minimum(ga,gc)>eps
 base=d-q[:,ids]@P[:,ids].T;mass=q[:,ids].sum(1,keepdim=True);worst=t.full_like(qa[:,0],t.inf)
 for h in ids:worst=t.minimum(worst,gap(base+mass*P[:,h])[j,v])
 for h in [a,c]:
  f=q.clone();f[j,a]=0;f[j,c]=0;f[j,h]=(qa+qc).flatten();errors.append(((f@P.T)-(A if h is a else C)).abs().max().item())
 out.append(t.stack([orig[j,v],orig.max(1).values,ga[j,v],gc[j,v],ga.max(1).values,gc.max(1).values,ge.max(1).values,worst,cert.sum(1),d.masked_fill(same,-t.inf).argmax(1),qa.flatten(),qc.flatten(),q.amax(1)],1).cpu().numpy())
 if i%512==0:print(i,time.time()-start)
assert max(errors)<eps
np.savez_compressed('p464.npz',x=np.concatenate(out),sel=sel,rival=c0[sel],err=errors,qsha=m['qsha'],psha=m['psha'],gallery=m['gallery']);print('done',len(sel),max(errors),time.time()-start)
