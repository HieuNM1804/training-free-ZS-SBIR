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


g=G[:,49]; V=[]
for a,cl in enumerate(I):
 # Each sketch is scored independently. Grouping only below this point.
 L=X[a,:,:,49].reshape(32,512)
 sx=t.stack([g@r for r in L]).reshape(16,2,1328)
 u=16*int(cl); sp=t.stack([g@r for r in g[u:u+16]])
 def delta(z):return z[...,u:u+16,None]-t.cat((z[...,:u],z[...,u+16:]),-1).unsqueeze(-2)
 kd=((sx+1)*.5).cpu(); rk=kd.topk(1328).indices.argsort(-1).cuda()+1
 d=delta(kd.cuda());M=delta(sp); pos=rk[...,u:u+16,None]
 W=((d<0)&(~t.eye(16,dtype=t.bool,device='cuda')[:,None,:,None])).double()/(16.*pos)
 assert (W.sum((-1,-2))<=1).all()
 win=(d>0).float();by_src=win.mean(1);out=[]
 for j in range(16):
  mask=(~t.eye(16,dtype=t.bool,device='cuda'))[:,:,None].expand_as(M).clone();mask[j]=False
  gap=abs(M-M[j]); yes=(M>0)&(M[j]>0);no=(M<0)&(M[j]<0)
  cells=[]
  for z in [mask,mask&yes,mask&yes&(gap<=.01),mask&yes&(gap<=.0025),mask&no]:
   n=z.sum(0);w=W[j]*(n>0);other=(by_src*z).sum(0)/n.clamp_min(1)
   cells.append(t.stack([r.sum((-1,-2)) for r in (w,w*win[j].flip(0),w*other,w*(M[j]-(M*z).sum(0)/n.clamp_min(1)),w*n,w*(win.flip(1)*z[:,None]).sum(0)/n.clamp_min(1),w*(win*z[:,None]).sum(0)/n.clamp_min(1))],-1))
  out.append(t.stack(cells,0))
 V.append(t.stack(out).cpu().numpy())
np.savez_compressed('d623v.npz',v=V,ids=I);print('done')
