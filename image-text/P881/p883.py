import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
a=np.load('p881.npz');ids=a['ids'];assert str(a['ref'])==cache['refsha'] and str(a['features'])==hashlib.sha256(Path('third881.bin').read_bytes()).hexdigest()
R=load('ref').reshape(1328,2,4,512)[ids].double();G=t.from_numpy(np.fromfile('third881.bin','<f4').reshape(-1,4,512)).cuda().double();assert len(G)==len(R)
T=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0].double();T=90*(T-T.mean(0));assert len(T)==32875
V=t.cat([R,G[:,None]],1);assert np.all(np.diff(ids)>0);res=[]
for c in np.unique(ids//16):
 j=np.flatnonzero(ids//16==c);n=len(j);A=V[j]@T.T;vs=[]
 for l in range(3):
  u=A[:,l];p=u[:,1];d=u[:,[2,0]]-p[:,None];b=A[:,(l+1)%3,1];z=A[:,(l+2)%3,1];y=t.cat([b-z,p-b,p-z]);v=[]
  for wt in [t.full_like(p,1/len(T)),p.softmax(1)]:
   def norm(r):
    h=(r-(r*wt[:,None]).sum(-1,keepdim=True))*wt[:,None].sqrt();return t.nn.functional.normalize(h,dim=-1)
   s=(norm(d)@norm(y[None]).transpose(-1,-2)).square().reshape(n,2,3,n);q=s[:,:,0];diag=q.diagonal(dim1=0,dim2=2).T;share=s[:,:,1:].mean(2).diagonal(dim1=0,dim2=2).T;v.append(t.stack([diag,(q.sum(2)-diag)/(n-1),share],-1))
  vs.append(t.stack(v,1))
 res.append(t.stack(vs,1).cpu().numpy())
np.savez_compressed('p883.npz',v=np.concatenate(res),ids=ids,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),features=str(a['features']));print('done')
