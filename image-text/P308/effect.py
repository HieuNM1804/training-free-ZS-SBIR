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
rng=np.random.default_rng(42);store=[];hist_all=[]
for side in [0,1]:
 j=group!=side;labels=g[j];ph=p[j].T.contiguous().cuda();l=200 if k else len(labels);r=t.arange(1,l+1).float().cuda();votes=data[side].argmax(1)[ids];tmp=[]
 for skip in [0,1]:
  v=votes[:,skip:];cnt=t.zeros((len(q),C),dtype=t.long).scatter_add_(1,v,t.ones_like(v));cnt[i,y]=-1
  bad=cnt.argmax(1);size=cnt[i,bad];bad[size==0]=-1
  mask=v==bad[:,None];top=mask&(mask.long().cumsum(1)==1)
  rnd=t.from_numpy(rng.random(tuple(v.shape)).argsort(1))<size[:,None]
  ids0=ids[:,skip:];outputs=[]
  for a0 in range(0,len(q),192):
   sl=slice(a0,a0+192);qq=q[sl];idx=ids0[sl];yy=y[sl];out=[]
   for md in [None,mask,top,rnd]:
    x=qq.clone()
    if md is not None:
     x.scatter_(1,idx,x.gather(1,idx)*(~md[sl]));x/=x.sum(1,keepdim=True)
    z=(x.cuda()@ph).cpu();gy=rank(z);out.append(AP(gy==yy[:,None].cuda()))
    if md is None:
     gy=labels[((1+z)*.5).topk(200,sorted=True).indices]
     hist=t.zeros((len(z),C),dtype=t.short).scatter_add_(1,gy,t.ones_like(gy,dtype=t.short));out.extend([bad[sl],size[sl],hist[t.arange(len(z)),bad[sl]]*(size[sl]>0)])
     if not skip:hist_all.append(hist)
     if not skip and not a0:assert (out[0]-DD[1-side][sl]).abs().mean()<1e-4
   outputs.append(t.stack(out,1))
  tmp.append(t.cat(outputs));print('finished',side,skip,flush=True)
 store.append(t.stack(tmp));del ph
np.savez_compressed('effect.npz',x=t.stack(store),y=y,group=group,hist=t.cat(hist_all).reshape(2,len(y),C),h=ids.int());print('done')
