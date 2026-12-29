import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);meta=json.loads(Path('cache.json').read_text());I=np.arange(83)[k::2];half=t.randperm(49)[:24]
def load(name,dims):
 p=Path(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name][0]
 a=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(len(I),16,*dims,13,512)).cuda();assert (a[...,:12,:].sum(-2)-a[...,12,:]).norm(dim=-1).max()<2e-5
 return a
G=t.empty(83,16,13,512,device='cuda')
for h in [0,1]:
 d=Path.cwd().parent/str(h);p=d/'photo.bin';assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((d/'cache.json').read_text())['photo'][0]
 G[h::2]=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,16,13,512).copy()).cuda()
G=G.flatten(0,1);X=load('ref',[2]);norm=t.nn.functional.normalize



def field(x):
 h=x[:,:12];u=x[:,12:13];p=h-(h*u).sum(-1,keepdim=True)*u
 power=p.flatten(1).norm(dim=1);assert p.sum(1).norm(dim=-1).max()<1.e-5
 return u.squeeze(1),p/power[:,None,None],power
g,C,power=field(G);perm=t.randperm(12,device='cuda')
while (perm==t.arange(12,device='cuda')).any():perm=t.randperm(12,device='cuda')
res=[]
for h,cl in enumerate(I):
 a=16*int(cl);r=t.arange(1328,device='cuda');neg=r[r//16!=int(cl)]
 for i in range(32):
  q,B,b=field(X[h].flatten(0,1)[i:i+1]);q=q[0];B=B[0];cs=g@q
  # PT from q to g is a -> a - <a,g> (q+g)/(1+q.g). C is tangent at g.
  assert cs.min()>-0.999
  T=(C@B.T)-(C@q)[:,:,None]*(g@B.T)[:,None,:]/(1+cs[:,None,None])
  agree=T.diagonal(dim1=1,dim2=2).sum(1)
  identity=(C.flatten(1)@B.flatten());sham=T[:,perm,t.arange(12)].sum(1)
  assert agree.abs().max()<1.0001 and (T.sum(1)).abs().max()<1e-5
  stats=t.stack([cs,agree,identity,sham,agree-sham],1).double()
  pos=r[a:a+16];pos=pos[pos!=a+i//2];n=stats[neg];p=stats[pos];out=[t.cat([t.zeros((15,1),device='cuda'),p-n.mean(0)],1)]
  for v0 in [cs,g@X[h,i//2,1-i%2,12],g@g[a+i//2]]:
   v,ix=v0[neg].sort();z=v0[pos];j=t.searchsorted(v,z).clamp(1,len(v)-1);lo,hi=v[j-1],v[j]
   f=n[ix[j-1]];d=p-f-(n[ix[j]]-f)*((z-lo)/(hi-lo).clamp_min(1.e-9))[:,None];width=t.maximum(z-lo,hi-z);width[(z<lo)|(z>hi)|(hi<=lo)]=10
   out.append(t.cat([width[:,None],d],1))
  res.append(t.stack(out).cpu().numpy())
v=np.array(res).reshape(len(I),32,4,15,6);rows=[]
for eps in [.005,.00125]:
 for mode,j in enumerate([0,1,2,3,1,2]):
  ok=v[:,:,j,:,0]<=eps
  if mode>=4:ok&=(v[:,:,1,:,0]<=eps)&(v[:,:,2,:,0]<=eps)
  rows.append(np.column_stack([ok.sum((1,2)),(v[:,:,j,:,1:]*ok[...,None]).sum((1,2)),ok.any(2).sum(1)]))
np.savez_compressed('d629.npz',rows=rows,ids=I);print('done')
