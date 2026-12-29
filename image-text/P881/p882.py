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
x=R[:,0];b=R[:,1,1];z=G[:,1];p=x[:,1];u=t.stack([x[:,2]-p,x[:,0]-p],1);v=b-z;out=[];assert v.norm(dim=1).min()>0
for c in np.unique(ids//16):
 j=np.flatnonzero(ids//16==c);n=len(j);assert n>=2
 diff=t.cat([v[j],v[np.roll(np.arange(len(R)),len(R)//2)[j]]]);assert (ids[np.roll(np.arange(len(R)),len(R)//2)[j]]//16!=c).all()
 h=t.cat([diff,p[j]-b[j],p[j]-z[j]]);d=u[j];m=((p[j]@T.T).softmax(1))[:,None,:];res=[]
 for D,H,W in [(d,h,None),(d@T.T,h@T.T,None),(d@T.T,h@T.T,m)]:
  if W is None:r=(D@H.T).square()/D.square().sum(-1,keepdim=True)/H.square().sum(-1)
  else:
   f=D-(D*W).sum(-1,keepdim=True);l=(H[None]-W@H.T.transpose(0,1) if False else H[None]-(W@H.T).transpose(1,2));r=((W*f)@l.transpose(1,2)).square()/(W*f.square()).sum(-1,keepdim=True)/(W*l.square()).sum(-1)[:,None]
  r=r.reshape(n,2,4,n);q,other,share1,share2=r.unbind(2);diag=q.diagonal(dim1=0,dim2=2).T;res.append(t.stack([diag,(q.sum(-1)-diag)/(n-1),other.mean(-1),(share1+share2).diagonal(dim1=0,dim2=2).T/2],-1))
 out.append(t.stack(res,1).cpu().numpy())
np.savez_compressed('p882.npz',cos2=np.concatenate(out),ids=ids,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),features=str(a['features']));print('done')
