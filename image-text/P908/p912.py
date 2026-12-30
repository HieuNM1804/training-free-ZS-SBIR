import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
a=np.load('p903.npz');assert sha('scores903.npy')==str(a['scores']);Z=np.load('scores903.npy',mmap_mode='c');L=t.from_numpy(np.load('labels.npz')['p']);out=[];err=[]
b=np.load('p909.npz');assert sha('scores909.npy')==str(b['scores']);other=np.load('scores909.npy',mmap_mode='c');moves=[]
counts=[]
for i,S in enumerate(other):
 D,R=S[:2].astype(float);assert (R>0).all();h=1-(D/R)**2;assert abs(h).max()<1.00001
 ok=L.numpy()==int(a['y'][i]);pos=np.flatnonzero(ok);neg=np.flatnonzero(~ok);row=[];nn=[]
 for x in [Z[i,2],R]:
  x=np.log(x.astype(float));nnx=neg[np.argsort(x[neg])];u=x[nnx];l=np.searchsorted(u,x[pos])-1;r=np.searchsorted(u,x[pos],'right');good=(l>=0)&(r<len(u));left=nnx[l.clip(0)];right=nnx[r.clip(max=len(u)-1)];good&=(x[pos]-x[left]<=.05)&(x[right]-x[pos]<=.05)
  v=np.array([D<R,h,x,D==R],float);base=v[:,pos];ctrl=(v[:,left]+v[:,right])/2
  top=np.isin(pos,np.argsort(-x)[:200]);
  for m in [good,good&top]:
   nn.append(m.sum());row.append(np.stack([base[:,m],ctrl[:,m]]).mean(2) if m.any() else np.full((2,4),np.nan))
 counts.append(nn);out.append(row)
np.savez_compressed('p912.npz',src=sha('p910.npz'),code=sha(__file__),Z=out,n=counts);print('done')
