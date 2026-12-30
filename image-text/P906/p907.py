import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
a=np.load('p903.npz');b=np.load('p906.npz');assert sha('scores906.npy')==str(b['sha']);Z=np.load('scores906.npy',mmap_mode='c');L=t.from_numpy(np.load('labels.npz')['p']);out=[];err=[]
first=[]
for i,S in enumerate(Z):
 y=int(a['y'][i]);s=t.from_numpy(S);p=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.);res=[];ranks=[]
 for limit in (N,200):
  ids=p.topk(limit).indices;hit=(L[ids]==y).double();d=hit.sum(1).clamp_min(1);term=hit*hit.cumsum(1)/t.arange(1,limit+1);ap=term.sum(1)/d
  kd=metrics.evaluate_batch([(x,y) for x in s],L,0 if limit==N else 200,100 if limit==N else 200)[:,0].double();err.append(float(abs(kd-ap).max()))
  res.append(t.stack([kd,term[:,:200].sum(1)/d,term[:,200:].sum(1)/d,term[:,:200].sum(1)/hit[:,:200].sum(1).clamp_min(1),hit[:,:200].sum(1)],1));ranks.append(ids[:,:200])
 out.append(t.stack(res).numpy());first.append((ranks[0]!=ranks[1]).sum(1).numpy())
out=np.array(out);ref=np.load('p905.npz')['D'];drift=np.max(abs(out[:,:,[0,3]]-ref[:,:,[2,3]]));print(max(err),drift);assert max(err)<2e-5 and drift<2.e-5
np.savez_compressed('p907.npz',src=sha('p906.npz'),code=sha(__file__),err=err,drift=drift,D=out,ties=first);print('done')
