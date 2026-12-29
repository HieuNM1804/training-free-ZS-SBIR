import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);meta=json.loads(Path('cache.json').read_text());I=np.arange(83)[k::2];half=t.randperm(49)[:24]
def load(name,dims):
 p=Path(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name][0]
 a=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(len(I),16,*dims,50,512)).cuda();assert (a[...,:49,:].sum(-2)-a[...,49,:]).norm(dim=-1).max()<2e-5
 return a
G=t.empty(83,16,512,device='cuda')
for h in [0,1]:
 d=Path.cwd().parent/str(h);p=d/'photo.bin';assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((d/'cache.json').read_text())['photo'][0]
 G[h::2]=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,16,50,512)[:,:,49].copy()).cuda()
G=G.flatten(0,1);X=load('ref',[2]);norm=t.nn.functional.normalize
stats=[];vals=[];checks=[]
for i,a in enumerate(X.reshape(-1,50,512)):
 C=a[:49].double();f=norm(a[49].double(),dim=0);L=norm(f-C);j=(L@f).argmin();u=L[j];x=u@f
 M=C[t.arange(49,device=C.device)!=j]
 Q=t.linalg.qr(M.T,mode='reduced')[0];d=C[j]-Q@(Q.T@C[j]);u=norm(f-d,dim=0);x=u@f
 r=t.randn_like(f);v=norm(r-f*(r@f),dim=0)*(1-x*x).clamp_min(0).sqrt()
 B=t.stack([f,u,norm(f-C[j]+d,dim=0),L[j],f*x+v,f*x-v]);checks.append((M@d).abs().max())
 proj=(G@d.float()).reshape(83,16);cl=int(I[i//32]);pos=proj[cl];neg=(proj.sum()-pos.sum())/1312
 stats.append(t.stack([(pos.sum()-pos[(i//2)%16])/15-neg,d.norm(),C[j].norm(),x]).cpu().numpy())
 o=(((B.float()@G.T)+1)*.5).cpu().topk(1328).indices;src=16*int(I[i//32])+(i%32)//2
 def ap(o):
  hit=(o//16==src//16).float();return ((hit.cumsum(1)*hit)/t.arange(1,o.size(1)+1)).sum(1)/hit.sum(1)
 vals.append(t.stack([ap(o),ap(o[o!=src].reshape(len(o),-1))]).numpy())
np.savez_compressed('ab618.npz',stats=stats,v=np.array(vals).reshape(-1,16,2,2,6),err=t.stack(checks).max().item(),ids=I);print('done')
