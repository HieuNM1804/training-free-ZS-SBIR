from pathlib import Path
import numpy as np,sys,torch as t,hashlib
from tf_sbir import metrics
t.set_num_threads(2);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);a=np.load('eval.npz');y=t.from_numpy(a['q']).long();g=t.from_numpy(a['p']).long();C=len(a['w']);n=len(g)
p=np.fromfile('posterior_p.bin','<f4').reshape(n,32875);q=t.from_numpy(np.fromfile('posterior_q.bin','<f4').reshape(len(y),32875));group=np.array([int(hashlib.sha256(b'42'+v.tobytes()).hexdigest()[-1],16)%2 for v in p]);p=t.from_numpy(p);ids=q.topk(512).indices[:,:32];perm=t.from_numpy(np.random.default_rng(42).permutation(len(q)));i=t.arange(len(q));data=[];DD=[]
def rank(x):return labels[((1+x)*.5).topk(l,sorted=True).indices].cuda()
def AP(h):return ((h.float().cumsum(1)*h/r).sum(1)/h.sum(1).clamp_min(1)).cpu()
data=t.from_numpy(np.fromfile('votes316.bin',np.uint8).reshape(2,32875)).long()
rng=np.random.default_rng(42);store=[]
for side in [0,1]:
 j=group!=side;labels=g;ph=p.T.contiguous().cuda();l=200 if k else len(labels);r=t.arange(1,l+1).float().cuda();v=data[side][ids];cnt=t.zeros((len(q),C),dtype=t.long).scatter_add_(1,v,t.ones_like(v));cnt[i,y]=-1
 bad=cnt.argmax(1);size=cnt[i,bad];bad[size==0]=-1
 mask=v==bad[:,None];top=mask&(mask.long().cumsum(1)==1);ww=q.gather(1,ids).double();removed=ww*mask;mass=removed.sum(1,keepdim=True)
 def spend(eligible,first):
  budget=mass-first.sum(1,keepdim=True);order=t.from_numpy(rng.random(tuple(ww.shape)).argsort(1));a1=(ww*eligible).gather(1,order)
  take=t.minimum(a1,(budget-(a1.cumsum(1)-a1)).clamp_min(0));return first+t.zeros_like(ww).scatter_(1,order,take)
 wrong=v!=y[:,None];wrong_mass=(ww*wrong).sum(1,keepdim=True)
 rng.random(tuple(ww.shape));state=rng.bit_generator.state
 literal=(ids==t.from_numpy(a['w']).long()[y,None])&~wrong
 def drop(protected):
  rng.bit_generator.state=state
  return spend(top.long().cumsum(1).bool()&~top&~protected,ww*top)
 tests=[drop(t.zeros_like(mask)),drop(literal),drop(~wrong&~literal),drop(~wrong)]
 forced=tests[3];err=max((b.sum(1,keepdim=True)-mass).abs().max() for b in tests);assert err<1e-10
 assert all((b>=0).all() and (b<=ww+1.e-12).all() for b in tests)
 outs=[]
 for start in range(0,len(q),512):
  sl=slice(start,start+512);row=[]
  for md in tests+[removed,None]:
   x=q[sl].clone()
   if md is not None:x.scatter_(1,ids[sl],(ww[sl]-md[sl]).clamp_min(0).float());x/=x.sum(1,keepdim=True)
   gy=rank((x.cuda()@ph).cpu());row.append(AP(gy==y[sl,None].cuda()))
   if start==0:
    score=(x.cuda()@ph).cpu();ref=metrics.evaluate_batch([(score[a1],int(y[a1])) for a1 in (0,1)],labels,200 if k else 0,200 if k else 100);assert (ref[:,0]-row[-1][:2]).abs().max()<2e-6
  outs.append(t.stack(row,1))
 store.append(t.cat([t.cat(outs),mass.float(),size[:,None],bad[:,None],wrong_mass.float(),(removed-forced).abs().sum(1,keepdim=True).float()/2],1));del ph;print(side,float(err),flush=True)
np.savez_compressed('mass316.npz',x=t.stack(store),y=y,group=group);print('done')
