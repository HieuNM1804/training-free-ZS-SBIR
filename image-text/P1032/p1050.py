from pathlib import Path
import numpy as np,torch as t,sys,time,hashlib
from tf_sbir import metrics
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
root=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ids=np.array([[10192, 1779, 5712, 13905, 1778, 708, 5004, 17635, 2297, 15026, 9110, 1393, 9450, 20055, 14728, 8529, 7559, 3330, -1, 1148, 10670, 8932, 11045, 22238, -1], [3598, 8657, 5690, 10200, 1026, 14528, 7188, 5419, 11793, 19106, -1, 982, 20055, 25559, -1, -1, 6791, 1148, 11045, 22238, 2492]][k])
p=np.load('labels.npz')['p'];N=len(p);out=[];labs=t.tensor(p);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True);assert T.shape==(32875,512)
unit=lambda x:t.nn.functional.normalize(x,dim=-1);D=unit(T-T.mean(0));post=lambda x:(90*(x@T.T)).softmax(-1);rng=np.random.default_rng(42)
for tag in (['1039','1041'] if k else ['1039b','1041']):
 b=np.load(f'p{tag}.npz');assert sha(f'scores{tag}.npy')==str(b['scores']) and sha(f'mu{tag}.bin')==str(b['mu']);S=np.load(f'scores{tag}.npy',mmap_mode='c');X=t.from_numpy(np.fromfile(f'mu{tag}.bin','<f4').reshape(-1,2636)[:,-512:].copy()).cuda()
 H=t.cat([post(x)for x in X[:N].split(32)]);Y=b['y'];print('gallery',tag)
 for i,(s,c) in enumerate(zip(S,Y)):
  raw=t.from_numpy(s.copy());a=(raw+1)*.5;order=a.topk(200 if k else N).indices.numpy()
  if not (p[order]!=c).any():
   rest=np.setdiff1d(np.arange(N),order);order=np.r_[order,rest[np.argsort(-a.numpy()[rest],kind='stable')]]
  f=int(p[order[p[order]!=c][0]]);w=ids[f];x=X[N+i];d=D[max(0,w)];h=t.dot(x,d).clamp(min=0)*(w>=0);z=unit(x-h*d)
  v=t.from_numpy(rng.normal(size=512).astype('f4')).cuda();v=unit(v-(v@x)*x);null=(1-h*h).sqrt()*x+h*v
  Q=post(t.stack([x,z,null,x,x,x]));S1=Q@H.T;e=abs(S1[0]-raw.cuda()).max().item();assert e<1e-5,e
  del1=(raw.double()-(Q[0,max(w,0)].double()*H[:,max(w,0)].double()).cpu()).clamp(min=0).float() if w>=0 else raw
  scores=[raw,del1,S1[1].cpu() if h.item()>0 else raw,S1[2].cpu() if h.item()>0 else raw]
  geom=abs((x@z)-(x@null)).item();assert geom<1e-5
  ap=metrics.evaluate_batch([(q,int(c)) for q in scores],labs,200 if k else 0,200 if k else 100)[:,0].tolist();assert abs(ap[0]-float(b['ap'][i,0]))<1e-5
  out.append([b['idx'][i],c,f,w,*ap,float(h),e,geom]);
  if i%2000==0:print(i,round(time.time()-start,1))
Z=np.array(out);Z=Z[np.argsort(Z[:,0])];assert np.isfinite(Z).all();np.savez_compressed('p1050.npz',out=Z,code=sha(__file__),elapsed=time.time()-start);print('done')
