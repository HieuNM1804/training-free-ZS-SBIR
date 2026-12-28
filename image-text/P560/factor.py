from factor558 import EXPECTED
import numpy as np, torch as t, sys, json
from pathlib import Path
k=int(sys.argv[1]);m=EXPECTED[k];ind=m.pop('idx');meta=json.loads(Path('encoded.json').read_text());assert all(meta[a]==m[a] for a in m)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
N=m['n'];P=t.from_numpy(np.memmap('posterior_p.bin','<f4','c',shape=(N,32875))).cuda();Q=np.memmap('posterior_q.bin','<f4','c',shape=(m['nq'],32875));g=np.load('eval.npz');labels=g['p'];y=g['q'][ind]
P2=P.square();mass=(P*(1-P)).sum(1).cpu().double().numpy();rows=[]
for i,j in enumerate(ind):
 q=t.from_numpy(Q[j]).cuda();s=(q@P.T).cpu();order=((s+1)*.5).topk(200).indices.numpy();rel=labels==y[i]
 d=s.double().numpy();assert (d>0).all()
 r=(q.square()@P2.T).cpu().double().numpy()/d**2
 values=np.stack([r,.5*np.log(np.maximum(1-r,1e-14)),-.5*np.log(mass)],1)
 l=np.log(d);neg=np.flatnonzero(~rel);neg=neg[np.argsort(l[neg],kind='stable')];x=l[neg]
 pos=np.flatnonzero(rel);lo=np.searchsorted(x,l[pos],'left')-1;hi=np.searchsorted(x,l[pos],'right');ok=(lo>=0)&(hi<len(x));pos=pos[ok];a=neg[lo[ok]];b=neg[hi[ok]]
 w=(l[pos]-l[a])/(l[b]-l[a]);assert ((w>0)&(w<1)).all()
 delta=values[pos]-(values[a]+w[:,None]*(values[b]-values[a]))
 err=np.maximum(l[pos]-l[a],l[b]-l[pos]);rank=np.isin(pos,order)
 def avg(mask):
  if not mask.any():return [0.,np.nan,np.nan,np.nan]
  return [mask.sum(),*delta[mask].mean(0)]
 rows.append([avg((err<=np.log1p(tol)) & (rank if top else True))for tol,top in [(0.01,True),(0.001,True),(0.05,True),(0.01,False)]])
np.savez_compressed('p560.npz',v=np.array(rows,dtype='f8'),y=y,idx=ind);print('done',flush=True)
