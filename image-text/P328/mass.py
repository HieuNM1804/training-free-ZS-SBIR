from pathlib import Path
import numpy as np,sys,torch as t,hashlib
from tf_sbir import metrics
t.set_num_threads(2);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);a=np.load('eval.npz');y=t.from_numpy(a['q']).long();g=t.from_numpy(a['p']).long();C=len(a['w']);n=len(g)
p=np.fromfile('posterior_p.bin','<f4').reshape(n,32875);q=t.from_numpy(np.fromfile('posterior_q.bin','<f4').reshape(len(y),32875));group=np.array([int(hashlib.sha256(b'42'+v.tobytes()).hexdigest()[-1],16)%2 for v in p]);p=t.from_numpy(p)
T=t.load('/kaggle/working/latent305a/frozen0.pt',map_location='cpu',weights_only=True)[0].cuda().double();M=T.mean(0);u=M/M.norm();D=T-M;W=t.linalg.solve(D.T@D,D.T).T
votes=t.from_numpy(np.fromfile('votes328.bin','u1').reshape(2,-1)).cuda();result=[]
for side in (0,1):
 j=group!=side;ph=p[j].T.contiguous().cuda();labels=g[j];l=200 if k else len(labels);r=t.arange(1,l+1).float().cuda();res=[]
 for i in range(0,len(y),512):
  sl=slice(i,i+512);a=q[sl].cuda();x=a.double().log()@W;v=x-(x@u)[:,None]*u;v*=x.norm(dim=1,keepdim=True)/v.norm(dim=1,keepdim=True);b=(v@T.T).float().softmax(-1);Y=y[sl].cuda();hit=votes[side]==Y[:,None];A=[a,b];Q=[w*hit for w in A];Z=[w*~hit for w in A];m=[w.sum(1,True) for w in Q];z=[w.sum(1,True) for w in Z];out=[]
  for j0 in range(8):
   w,f,h=j0&1,(j0>>1)&1,j0>>2
   B=Q[f]*(m[w]/m[f])+Z[h]*(z[w]/z[h]);assert t.isfinite(B).all() and (B.sum(1)-1).abs().max()<1.e-5
   score=(B@ph).cpu();idx=((score+1)*.5).topk(l,sorted=True).indices;H=(labels[idx].cuda()==Y[:,None]).float();ap=((H.cumsum(1)*H/r).sum(1)/H.sum(1).clamp_min(1)).cpu();out.append(ap)
   if i==0:
    ref=metrics.evaluate_batch([(score[0],int(Y[0]))],labels,200 if k else 0,200 if k else 100);assert abs(ref[0,0]-ap[0])<2e-6
  res.append(t.cat([t.stack(out,1),m[0].cpu(),m[1].cpu()],1))
 result.append(t.cat(res));del ph;print('side',side,flush=True)
np.savez_compressed('mass328.npz',x=t.stack(result),y=y,group=group);print('done')
