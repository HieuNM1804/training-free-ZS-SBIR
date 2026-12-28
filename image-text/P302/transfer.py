from pathlib import Path
import numpy as np,sys,torch as t,hashlib
from tf_sbir import metrics
t.set_num_threads(2);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);a=np.load('eval.npz');y=t.from_numpy(a['q']).long();g=t.from_numpy(a['p']).long();C=len(a['w']);n=len(g)
p=np.fromfile('posterior_p.bin','<f4').reshape(n,32875);q=t.from_numpy(np.fromfile('posterior_q.bin','<f4').reshape(len(y),32875));group=np.array([int(hashlib.sha256(b'42'+v.tobytes()).hexdigest()[-1],16)%2 for v in p]);p=t.from_numpy(p);ids=q.topk(512).indices[:,:32];perm=t.from_numpy(np.random.default_rng(42).permutation(len(q)));i=t.arange(len(q));data=[];DD=[]
for side in range(2):
 j=group==side;ph=p[j].T.contiguous();labels=g[j];l=200 if k else len(labels);r=t.arange(1,l+1).float().cuda();ap=[]
 def rank(x):return labels[((1+x)*.5).topk(l,sorted=True).indices].cuda()
 def AP(h):return ((h.float().cumsum(1)*h/r).sum(1)/h.sum(1).clamp_min(1)).cpu()
 for a0 in range(0,len(ph),512):
  x=ph[a0:a0+512];gy=rank(x);u=t.stack([AP(gy==c) for c in range(C)],1);ap.append(u)
  if a0%4096==0:
   ref=metrics.evaluate_batch([(x[0],a0%C)],labels,200 if k else 0,200 if k else 100);assert abs(ref[0,0]-u[0,a0%C])<2e-6;print(side,a0,flush=True)
 data.append(t.cat(ap));P=ph.cuda();D=[]
 for a0 in range(0,len(q),512):
  out=(q[a0:a0+512].cuda()@P).cpu();D.append(AP(rank(out)==y[a0:a0+512,None].cuda()))
 DD.append(t.cat(D));del P
out=[]
for side in range(2):
 z=data[side][ids,y[:,None]];other=data[1-side];W=ids[i,z.argmax(1)];sh=ids[perm];wrong=other[sh[i,data[side][sh,y[:,None]].argmax(1)],y];V=other[ids,y[:,None]]
 out.append(t.stack([DD[1-side],V[:,0],V.max(1).values,other[W,y],wrong,(W==ids[i,V.argmax(1)]).float()],1))
np.savez_compressed('transfer302.npz',x=t.stack(out),group=group,y=y,ap=t.stack(data));print('done')
