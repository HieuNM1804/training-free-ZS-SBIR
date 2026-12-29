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

def parts(z):
 g=norm(z[:,49],dim=1)
 c=z[:,:49]
 r=c-(c*g[:,None]).sum(2,keepdim=True)*g[:,None]
 return g,norm(r.flatten(1),dim=1).reshape_as(r)
g,R=parts(G);perm=t.randperm(512,device='cuda');sgn=t.randint(0,2,(512,),device='cuda')*2-1
Z=R[:,:,perm]*sgn;Z=Z-(Z*g[:,None]).sum(-1,keepdim=True)*g[:,None];Z=norm(Z.flatten(1)).reshape_as(R)
assert (R*g[:,None]).sum(-1).abs().max()<1e-5
V=[]
for i,x in enumerate(X.reshape(-1,50,512)):
 f,S=parts(x[None]);f=f[0];cs=g@f;ray=cs.clamp_min(0).square()
 scores=t.stack([cs,ray,ray+(R@f).square().sum(1),ray+(Z@f).square().sum(1),ray+(g@S[0].T).square().sum(1)])
 assert scores.isfinite().all() and scores.max()<1.00005
 o=(((scores+1)*.5).cpu()).topk(1328).indices;src=16*int(I[i//32])+(i//2)%16
 def ap(o):
  hit=(o//16==src//16).float();return ((hit.cumsum(1)*hit)/t.arange(1,o.size(1)+1)).sum(1)/hit.sum(1)
 V.append(t.stack([ap(o),ap(o[o!=src].reshape(len(o),-1))]).numpy())
np.savez_compressed('ab622.npz',v=np.array(V).reshape(-1,16,2,2,5),ids=I);print('done')
