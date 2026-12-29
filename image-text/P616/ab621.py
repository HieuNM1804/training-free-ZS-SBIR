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
stats=[];vals=[];checks=[]
perm=t.randperm(512,device=G.device);sgn=t.randint(0,2,(512,),device=G.device)*2-1
for i,a in enumerate(X.reshape(-1,50,512)):
 C=a[:49].double();f=norm(a[49].double(),dim=0);L=norm(f-C);j=(L@f).argmin();u=L[j];x=u@f
 M=C[t.arange(49,device=C.device)!=j]
 Q=t.linalg.qr(M.T,mode='reduced')[0];d=C[j]-Q@(Q.T@C[j]);u=norm(f-d,dim=0);x=u@f
 d=norm(d,dim=0);cl=int(I[i//32]);src=16*cl+(i//2)%16
 score=G[:,49]@f.float();pos=t.arange(cl*16,cl*16+16,device='cuda');pos=pos[pos!=src];neg=t.arange(len(G),device='cuda');neg=neg[neg//16!=cl]
 v,ix=score[neg].sort();q=score[pos];j=t.searchsorted(v,q).clamp(1,len(v)-1);lo,hi=v[j-1],v[j]
 u=t.cat([pos,neg[ix[j-1]],neg[ix[j]]]);z=G[u,:49].double();g=norm(G[u,49].double(),dim=1)
 residual=z-(z*g[:,None,:]).sum(-1,keepdim=True)*g[:,None,:]
 trace=residual.square().sum((1,2)).clamp_min(1.e-12)
 def energy(v):
  tangent=norm(v[None,:]-(g@v)[:,None]*g)
  return (residual@tangent[:,:,None]).square().sum((1,2))
 E=energy(f);control=energy(f[perm]*sgn);rho=E/trace;sham=control/trace
 stat=t.stack([rho,sham,rho-sham,E,control,trace],1);a,b,c=stat.chunk(3,0);diff=a-b-(c-b)*((q-lo)/(hi-lo).clamp_min(1.e-9))[:,None];width=t.maximum(q-lo,hi-q);width[(q<lo)|(q>hi)|(hi<=lo)]=10
 vals.append(t.cat([width[:,None],diff],1).cpu().numpy())
v=np.array(vals).reshape(len(I),32,15,7);rows=[]
for eps in [.005,.00125]:
 ok=v[:,:,:,0]<=eps;rows.append(np.concatenate([ok.sum((1,2))[:,None],(v[:,:,:,1:]*ok[...,None]).sum((1,2),dtype='f8'),(ok.sum(2)>0).sum(1)[:,None]],1))
np.savez_compressed('ab621.npz',rows=rows,ids=I);print('done')
