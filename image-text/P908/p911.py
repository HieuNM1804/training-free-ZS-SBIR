import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
a=np.load('p903.npz');assert sha('scores903.npy')==str(a['scores']);Z=np.load('scores903.npy',mmap_mode='c');L=t.from_numpy(np.load('labels.npz')['p']);out=[];err=[]
b=np.load('p909.npz');assert sha('scores909.npy')==str(b['scores']);other=np.load('scores909.npy',mmap_mode='c');moves=[]
d=np.load('p910.npz')['D'];freq=[]
for i,S in enumerate(other):
 y=int(a['y'][i]);D,R=S[:2];g=np.where(D<R,0,np.where(D>R,1,2));freq.append([np.bincount(g[L.numpy()==y],minlength=3),np.bincount(g[L.numpy()!=y],minlength=3)])
 p=((t.from_numpy(S[:2])+1)*.5).clamp(t.finfo(t.float32).eps,1.);row=[]
 for u,m in enumerate((N,200)):
  for j,ix in enumerate(p.topk(m).indices.numpy()):
   hit=L.numpy()[ix]==y;cat=g[ix];den=hit.sum();m0=np.zeros((3,3))
   for neg in range(3):
    v=np.cumsum((~hit)&(cat==neg))/np.arange(1,m+1)/max(den,1)
    m0[:,neg]=np.bincount(cat[hit],weights=v[hit],minlength=3)
   err.append(abs(m0.sum()+int(den==0)+d[i,u,4+j,0]-1));row.append([*m0.ravel(),int(den==0),*np.bincount(cat[hit],minlength=3)])
 out.append(row)
assert max(err)<2e-5
np.savez_compressed('p911.npz',src=sha('p910.npz'),code=sha(__file__),err=err,Z=out,freq=freq);print('done')
