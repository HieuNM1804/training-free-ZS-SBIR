import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);meta=json.loads(Path('cache.json').read_text());I=np.arange(83)[k::2];half=t.randperm(49)[:24]
def load(name,dims):
 p=Path(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name][0]
 a=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(len(I),16,*dims,50,512)).cuda();assert (a[...,:49,:].sum(-2)-a[...,49,:]).norm(dim=-1).max()<2e-5
 return a
G=t.empty(83,16,50,512,device='cuda')
for h in [0,1]:
 d=Path.cwd().parent/str(h);p=d/'photo.bin';assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((d/'cache.json').read_text())['photo'][0]
 G[h::2]=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,16,50,512).copy()).cuda()
G=G.flatten(0,1);X=load('ref',[2]);norm=t.nn.functional.normalize


V=[];err=[];idx=t.arange(16,device='cuda');a,b=t.where(idx[:,None]!=idx)
for h,cl in enumerate(I):
 x=X[h,:,:,49].double();z=G[16*cl:16*cl+16].double()
 # Two held-out controls avoid correlating the two residual baselines.
 r=idx.expand(len(a),16); r=r[(r!=a[:,None])&(r!=b[:,None])].reshape(-1,14)
 f=t.stack([z[a,49],z[b,49]],-1);U=t.linalg.qr(f,mode='reduced')[0]
 def basis(ids):
  C=z[ids,:48].mT;C=C-U@(U.mT@C)
  Q,L=t.linalg.qr(C,mode='reduced');err.append(t.stack([(Q.mT@U).abs().max(),L.diagonal(dim1=1,dim2=2).abs().min()]))
  return Q
 A=basis(a);B=basis(b)
 def moments(i):
  D=x[i,None]-x[r];out=[]
  for Q in [None,U,A,B]:
   y=D if Q is None else (D.flatten(1,2)@Q).view(len(i),14,2,-1)
   u,v=y.unbind(2);diag=(u*v).sum((1,2));cross=((u.sum(1)*v.sum(1)).sum(1)-diag)/(14*13)
   out.append(t.stack([cross,u.square().sum((1,2))/14,v.square().sum((1,2))/14],1))
  return t.stack(out,1)
 m=moments(a);swap=moments(b);reorder=t.argsort(b*16+a)
 check=abs(swap-m[reorder][:,[0,1,3,2]]).max();assert check<1.e-9,check
 V.append(m.mean(0).cpu().numpy())
e=t.stack(err);print('orth',e[:,0].max().item(),'min diag',e[:,1].min().item());assert e[:,0].max()<1.e-6
np.savez_compressed('d624.npz',v=V,ids=I,err=e.cpu().numpy());print('done')
