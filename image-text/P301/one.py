from pathlib import Path
import numpy as np,sys,torch as t
from tf_sbir import metrics
k=int(sys.argv[1]);a=np.load('eval.npz');y=t.from_numpy(a['q']).long();g=t.from_numpy(a['p']).long();w=t.from_numpy(a['w']).long();C=len(w);n=len(g);l=200 if k else n
t.set_num_threads(2);t.set_grad_enabled(False)
p=t.from_numpy(np.fromfile('posterior_p.bin',dtype='<f4').reshape(n,32875)).T.contiguous();q=t.from_numpy(np.fromfile('posterior_q.bin',dtype='<f4').reshape(len(y),32875))
r=t.arange(1,l+1).float().cuda();ap=[];direct=[]
for i in range(0,len(p),512):
 x=p[i:i+512];idx=((1+x)*.5).topk(l,sorted=True).indices;gY=g[idx].cuda();s=[]
 for c in range(C):
  h=(gY==c).float();s.append((h.cumsum(1)*h/r).sum(1)/h.sum(1).clamp_min(1))
 u=t.stack(s,1).cpu();ap.append(u)
 if i%2048==0:
  ref=metrics.evaluate_batch([(x[j],(i+j)%C)for j in (0,1)],g,200 if k else 0,200 if k else 100);assert (ref[:,0]-u[t.arange(2),[i%C,(i+1)%C]]).abs().max()<2e-6
  print(i,flush=True)
ap=t.cat(ap);ids=q.topk(512).indices;z=ap[ids,y[:,None]];arr=[1,5,32,512];best=t.stack([z[:,:j].max(1).values for j in arr],1);words=t.stack([ids[t.arange(len(y)),z[:,:j].argmax(1)] for j in arr],1)
np.savez_compressed('one301.npz',v=best,b=words,h=ids[:,:32],gt=ap[w[y],y],whole=ap.max(0).values[y],top=ap.argmax(0)[y],w=w,y=y);print('done')
