from pathlib import Path
import numpy as np,sys,torch as t,hashlib
import os
work=Path.cwd();os.chdir(Path("/kaggle/working/wrong308a")/sys.argv[1])
t.set_num_threads(2);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);a=np.load('eval.npz');y=t.from_numpy(a['q']).long();g=t.from_numpy(a['p']).long();C=len(a['w']);n=len(g)
p=np.fromfile('posterior_p.bin','<f4').reshape(n,32875);q=t.from_numpy(np.fromfile('posterior_q.bin','<f4').reshape(len(y),32875));group=np.array([int(hashlib.sha256(b'42'+v.tobytes()).hexdigest()[-1],16)%2 for v in p]);p=t.from_numpy(p);ids=q.topk(512).indices[:,:32];perm=t.from_numpy(np.random.default_rng(42).permutation(len(q)));i=t.arange(len(q));data=[];DD=[]
for side in range(2):
 j=group==side;ph=p[j].T.contiguous();labels=g[j];l=200 if k else len(labels);r=t.arange(1,l+1).float().cuda();ap=[]
 def rank(x):return labels[((1+x)*.5).topk(l,sorted=True).indices].cuda()
 def AP(h):return ((h.float().cumsum(1)*h/r).sum(1)/h.sum(1).clamp_min(1)).cpu()
 for a0 in range(0,len(ph),512):
  x=ph[a0:a0+512];gy=rank(x);u=t.stack([AP(gy==c) for c in range(C)],1);ap.append(u)
 data.append(t.cat(ap))
# Labelled post-hoc experiment only. Inputs are cached photo scores and ranks.
b=np.load(work/'p376.npz');assert np.array_equal(b['y'],y.numpy());ix=np.flatnonzero((b['ranks']>32).all(1));Y=y[ix];H=ids[ix];out=[];chosen=[]
rng=np.random.default_rng(42)
for side in range(2):
 j=group!=side;ph=p[j].T.contiguous();labels=g[j];cut=200 if k else len(labels);r=t.arange(1,cut+1).float().cuda()
 W=H.gather(1,t.argsort(data[side][H,Y[:,None]],dim=1,descending=True,stable=True));z=W[t.arange(len(ix)),t.from_numpy(rng.integers(2,32,len(ix)))];chosen.append(t.stack([W[:,0],W[:,1],z],1));chunks=[]
 for J in t.arange(len(ix)).split(128):
  a,b,c=[ph[v[J]] for v in (W[:,0],W[:,1],z)]
  def measure(x):return AP((labels[((1+x)*.5).topk(cut,sorted=True).indices]==Y[J,None]).cuda())
  chunks.append(t.stack([measure(x) for x in (a,b,(a+b)*.5,(a+c)*.5)],1))
 out.append(t.cat(chunks));print('side',side,len(ix),flush=True)
np.savez_compressed(work/'p426.npz',ix=ix,y=Y.numpy(),g=group,w=t.stack(chosen).numpy(),ap=t.stack(out).numpy());print('done',len(ix),flush=True)
