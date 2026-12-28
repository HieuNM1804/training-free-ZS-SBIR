from pathlib import Path
import torch as t, numpy as np, sys
from tf_sbir import metrics
t.set_num_threads(2);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);z=np.load('eval.npz');b=np.load('cand317.npz');idx=b['idx'];new=t.from_numpy(b['h'].astype('int64'));y=t.from_numpy(z['q'][idx]).long();g=t.from_numpy(z['p']).long();q=t.from_numpy(np.memmap('posterior_q.bin',mode='r',dtype='<f4').reshape(-1,32875)[idx].copy());p=t.from_numpy(np.fromfile('posterior_p.bin','<f4').reshape(-1,32875));n=len(g);l=200 if k else n
val,ix=q.topk(512);fresh=~(new[:,:,None]==ix[:,None,:32]).any(-1);nn=fresh.sum(1);target=(val[:,30]+val[:,31])/2;good=(val[:,30]>target)&(target>val[:,31]);d=t.cat([new,ix[:,32:64]],1);use=t.cat([fresh,t.arange(32)<nn[:,None]],1)&good[:,None];extra=t.where(use,(target[:,None]-q.gather(1,d)).clamp_min(0),0.);pos=t.arange(1,l+1).float().cuda();pt=p.T.contiguous().cuda();out=[]
for i in range(0,len(q),32):
 sl=slice(i,i+32);s=q[sl].cuda()@pt;w=pt[d[sl].cuda()];score=t.cat([s[:,None],s[:,None]+extra[sl].cuda()[:,:,None]*w],1).cpu();hit=g[((1+score)*.5).topk(l,sorted=True).indices]==y[sl,None,None];h=hit.float().cuda();ap=((h.cumsum(2)*h/pos).sum(2)/h.sum(2).clamp_min(1)).cpu();out.append(ap)
 if i==0:
  ref=metrics.evaluate_batch([(score[0,j],int(y[0])) for j in [0,1,33]],g,200 if k else 0,200 if k else 100);assert (ref[:,0]-ap[0,[0,1,33]]).abs().max()<2e-6
np.savez_compressed('candres317.npz',ap=t.cat(out),idx=idx,use=use,y=y);print('done')
