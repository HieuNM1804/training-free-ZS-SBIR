import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
a=np.load('p903.npz');assert sha('scores903.npy')==str(a['scores']);Z=np.load('scores903.npy',mmap_mode='c');L=t.from_numpy(np.load('labels.npz')['p']);out=[];err=[]
for i,S in enumerate(Z):
 y=int(a['y'][i]);s=t.from_numpy(S[2:]);ids=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;h=(L[ids]==y).double();d=h.sum(1).clamp_min(1);terms=h*h.cumsum(1)/t.arange(1,cut+1);A=terms[:,:200].sum(1);R=terms[:,200:].sum(1)/d;ap=A/d+R
 kd=metrics.evaluate_batch([(x,y) for x in s],L,200 if k else 0,200 if k else 100);err.append(max(abs(kd[:,0].numpy()-ap.numpy()).max(),abs(ap.numpy()-a['v'][i,0,2:]).max()))
 base=ids[0,:200];pos=h[0,:200];row=[]
 for j in (1,2):
  ix=ids[j,:200];b=t.full((N,),-1);b[ix]=t.arange(200);keep=b[base]>=0
  # All original 200 under the candidate, descending KD score with ties stable by original rank.
  val=((s[j,base]+1)*.5).clamp(t.finfo(t.float32).eps,1.);change=pos[val.argsort(descending=True,stable=True)];numer=(change*change.cumsum(0)/t.arange(1,201)).sum();inside=(numer-A[0])/d[0];member=(A[j]-numer)/d[0];norm=A[j]*(1/d[j]-1/d[0]);tail=R[j]-R[0]
  w=.5*(1/d[0]+1/d[j]);row.append([inside,member,norm,tail,ap[j]-ap[0],(A[j]-A[0])*w,.5*(A[j]+A[0])*(1/d[j]-1/d[0]),(~keep).sum(),(val.unique().numel()<200)])
 out.append(row)
assert max(err)<2e-5
np.savez_compressed('p904.npz',z=np.array(out,dtype=float),err=err,code=sha(__file__),src=sha('p903.npz'));print('done')
