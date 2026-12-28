"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
rng=np.random.default_rng(42);side=np.zeros(N,dtype=bool)
for c in np.unique(y):
 ids=rng.permutation(np.where(e['p']==c)[0]);side[ids[::2]]=True
parts=[np.ones(N,bool),side,~side];refAP=np.concatenate([np.load(f)['x'] for f in sorted(base.glob('part*.npz'))])[:,1:,0]
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();store=[];sel=[];gap=[];alt=[]
prior=np.load('p353.npz');assert np.array_equal(prior['side'],side) and np.array_equal(prior['y'],y)
# Orthogonal ranges computed solely from a single sketch.
center=T-T.mean(0); F=P@center; labels=g.numpy(); store=[];drift=[]
for i,x in enumerate(X):
 prob=(90*(x@T.T)).softmax(1);u=x[:1];ids=prob[0].topk(22).indices
 def tangent(a):return a-((a@u.T)/(u@u.T))*u
 z=tangent(x[1:]);bases=t.stack([z,tangent(z.roll(1,1)),tangent(center[ids])])
 Q,R=t.linalg.qr(bases.double().transpose(1,2));assert R.diagonal(dim1=1,dim2=2).abs().min()>1.e-8
 scores=((prob@P.T).cpu()+1)*.5; coeff=[];ap=[]
 for h in (1,2):
  subset=np.flatnonzero(parts[h]); full=scores[:,subset];idx=full.topk(len(subset),sorted=True).indices[0].numpy()
  if k:
   top=full.topk(100,sorted=True).indices[0].numpy();valid=np.ones(len(subset),bool);valid[top]=False;idx=np.r_[top,idx[valid[idx]]]
  for size in [len(idx),100]:
   key=subset[idx[:size]];hit=labels[key]==y[i];nrel=hit.sum();a=np.zeros(len(labels));rank=np.arange(1,size+1);neg=(~hit).cumsum();q0=hit/rank/max(1,nrel)
   a[key]=neg*q0-(~hit)*np.cumsum(q0[::-1])[::-1];err=neg@q0
   assert abs(a.sum())<1.e-8 and np.isclose(a[a>0].sum(),err)
   coeff.append(a);ap.append((1-err) if nrel else 0.)
  drift.append(abs(ap[-2+k]-prior['quad'][i,3-h,0]))
 d=tangent(t.tensor(np.stack(coeff),device='cuda',dtype=t.float32)@F).double().reshape(2,2,512)
 valid=d.norm(dim=2)>0;unit=d/d.norm(dim=2,keepdim=True).clamp_min(1e-30);pr=unit.flatten(0,1)@Q
 pr=pr.reshape(3,2,2,22);energy=pr.square().sum(3);cross=(pr[:,0]*pr[:,1]).sum(2);full=(unit[0]*unit[1]).sum(1)
 store.append(t.cat([energy.flatten(),cross.flatten(),full,valid.flatten()]).cpu().numpy())
 if i%250==0:print(i,time.time()-start,max(drift),flush=True)
assert max(drift)<1.e-5
np.savez_compressed('p363.npz',values=store,side=side,y=y,gap=drift);print('done',time.time()-start,flush=True)
