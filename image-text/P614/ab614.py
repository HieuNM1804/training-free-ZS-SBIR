import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);meta=json.loads(Path('cache.json').read_text());I=np.arange(83)[k::2];half=t.randperm(49)[:24]
def load(name,dims):
 p=Path(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name][0]
 a=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(len(I),16,*dims,50,512)).cuda();assert (a[...,:49,:].sum(-2)-a[...,49,:]).norm(dim=-1).max()<2e-5
 return a
X=load('ref',[2]);Y=load('photo',[])
def score(a,b):
 def parts(v):
  C=v[:,:49];f=v[:,49];F=f[:,:,None]*f[:,None,:];D=C.mT@C
  u=C[:,half].sum(1);w=f-u;H=u[:,:,None]*w[:,None,:];L=t.nn.functional.normalize(t.stack([F,D,F-D,H+H.mT]).flatten(2),dim=-1)
  return f,L
 f,(F,D,T,H)=parts(a);g,(G,E,V,J)=parts(b)
 return t.stack([f@g.T,F@G.T,T@V.T,F@V.T,D@E.T,T@G.T,H@J.T,F@J.T])
rows=[]
for i in range(len(X)):
 q=X[i,:,0];r=[]
 for target in (X[:,:,1],Y):
  same=score(q,target[i]);slots=t.arange(16,device='cuda');cross=t.stack([score(q[j:j+1],target[(i+slots)%len(X),j])[:,0] for j in range(16)],1)
  assert (cross[:,:,0]-same.diagonal(dim1=1,dim2=2)).abs().max()<.001
  r.append(t.stack([same,cross]))
 rows.append(t.stack(r))
R=t.stack(rows);assert R.isfinite().all()
pos=R[:,:,0].diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
W=((pos>R[:,:,0]).float()+.5*(pos==R[:,:,0])).sum(-1)-.5
neg=R[:,:,1,...,1:];D=((pos>neg).float()+.5*(pos==neg)).sum(-1)
s=R[:,:,0];mask=~t.eye(16,dtype=t.bool,device='cuda')
other=s[...,mask].reshape(*s.shape[:-1],15,1)
compare=neg.unsqueeze(-2)
otherwins=((other>compare).float()+.5*(other==compare)).mean(-1).sum(-1)
np.savez_compressed('ab614.npz',wins=t.stack([D,otherwins],dim=2).cpu().numpy(),ids=np.arange(83)[k::2]);print('done')
