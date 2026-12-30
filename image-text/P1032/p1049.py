from pathlib import Path
import numpy as np,torch as t,sys,time,hashlib
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=np.load('labels.npz')['p'];N=len(p);C=p.max()+1;cut=200 if k else N;out=[]
for tag in (['1039','1041'] if k else ['1039b','1041']):
 b=np.load(f'p{tag}.npz');assert sha(f'scores{tag}.npy')==str(b['scores']);S=np.load(f'scores{tag}.npy',mmap_mode='c')
 for i,c in enumerate(b['y']):
  a=(t.from_numpy(S[i].copy())+1)*.5;order=a.topk(cut).indices.numpy()
  if cut<N:
   rest=np.setdiff1d(np.arange(N),order);order=np.r_[order,rest[np.argsort(-a.numpy()[rest],kind='stable')]]
  y=p[order];r=np.flatnonzero(y==c)+1;j=np.arange(1,len(r)+1);first=y[y!=c][0];cnt=np.zeros((C,len(r)+1),int)
  np.add.at(cnt,(y,np.searchsorted(r,np.arange(1,N+1))),1);cnt[c]=0;L=cnt[:,:-1].cumsum(1);R=r-L;assert (R>=j).all()
  A=(j/R*(R<=cut)).sum(1)/np.maximum((R<=cut).sum(1),1);assert abs(A[c]-b['ap'][i,0])<1e-5
  if i%100==0:
   d=A.argmax();v=np.r_[y[y!=d],y[y==d]] if d!=c else y;u=np.flatnonzero(v[:cut]==c)+1;assert abs(A[d]-(np.arange(1,len(u)+1)/u).sum()/max(1,len(u)))<1e-9
  out.append([b['idx'][i],c,A[c],A.max(),(A.sum()-A[c])/(C-1),A[first],(L[A.argmax()]>0).mean(),A.argmax(),first])
 print(tag,len(out))
Z=np.array(out);Z=Z[np.argsort(Z[:,0])];np.savez_compressed('p1049.npz',out=Z,code=sha(__file__),elapsed=time.time()-start);print('done')
