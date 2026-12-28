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
 mask=(err<=np.log1p(0.01))&rank
 if not mask.any():rows.append([0,np.nan,np.nan]);continue
 qt=q.double();sq=qt.sort(descending=True).values.clamp_min(1.e-200)
 denom=t.arange(len(q),0,-1,device=q.device,dtype=t.float64)
 ix=np.stack([v[mask] for v in (pos,a,b)],1).ravel();u,inverse=np.unique(ix,return_inverse=True);vals=[]
 for chunk in t.as_tensor(u,device=q.device).split(96):
  pc=P[chunk].double();peak=(pc*qt).amax(1,keepdim=True)
  bound=(peak/sq)*(1-1.e-13)
  blocked=len(q)-t.searchsorted(pc.sort(dim=1).values,bound)
  assert (blocked[:,0]>0).all()
  logcdf=t.log1p(-(blocked/denom).clamp_max(1.)).sum(1)
  assert not t.isnan(logcdf).any()
  vals.append(t.stack([peak.flatten(),logcdf],1).cpu().numpy())
 x=np.concatenate(vals)[inverse].reshape(-1,3,2);m=x[:,:1];others=x[:,1:];wins=((m>others)+0.5*(m==others)).mean((0,1));rows.append([mask.sum(),*wins])
np.savez_compressed('p563.npz',v=rows,idx=ind,y=y);print('done',flush=True)
