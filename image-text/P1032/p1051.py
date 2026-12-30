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
  Q=post(t.stack([x,z,x,x,x,x]));Q[2,max(w,0)]=0 if w>=0 else Q[2,max(w,0)]
  S1=(Q@H.T).cpu();err=abs(S1[0]-raw).max().item();assert err<1e-5
  details=[]
  for score in (raw,S1[1] if h.item()>0 else raw,S1[2] if w>=0 else raw):
   score=(score+1)*.5;limit=200 if k else N;ix=score.topk(limit).indices.numpy();cl=p[ix];r=np.where(cl==c)[0]+1
   def ap(r):return ((np.arange(1,len(r)+1))/r).sum()/max(1,len(r))
   keep=cl[cl!=f]
   if k and len(keep)<200:
    rest=np.setdiff1d(np.arange(N),ix);rest=rest[p[rest]!=f];u=rest[np.argsort(-score.numpy()[rest],kind='stable')[:200-len(keep)]];keep=np.r_[keep,p[u]]
   details.extend([ap(r),ap(np.where(keep==c)[0]+1)])
  fv=order[p[order]==f][0];pos=order[p[order]==c]
  if not len(pos):pos=np.where(p==c)[0];pos=pos[raw.numpy()[pos].argmax():][:1]
  a=np.array([fv,pos[0]]);share=(Q[0,max(w,0)]*H[a,max(w,0)]).cpu().numpy()/raw.numpy()[a] if w>=0 else np.zeros(2)
  out.append([b['idx'][i],c,f,w,*details,*share,err])
  if i%4000==0:print(i,round(time.time()-start,2))
Z=np.array(out);Z=Z[np.argsort(Z[:,0])];assert np.isfinite(Z).all();np.savez_compressed('p1051.npz',out=Z,code=sha(__file__),elapsed=time.time()-start);print('done')
