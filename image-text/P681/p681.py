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

root=Path('/kaggle/working/abd630');d=root/str(k);m=json.loads((d/'cache.json').read_text());assert m['sha']==meta['sha']
def get(name):
 p=d/(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==m[name][0]
 return t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,4,512)).cuda()
P=get('p')[m['N']:];Q=get('ref').view(83,32,4,512)[k::2].flatten(0,1)
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
g,R=parts(G);errP=t.norm(P[:,3]-g,dim=1).max();assert errP<3e-5,errP
post=lambda x:(90*(x@T.T)).softmax(-1)

S=parts(X.reshape(-1,50,512))[1]
def odds(p,h):
 M=(h*p[:,None])@h.transpose(1,2);c=((M@h)*h).sum(1);u=p/c
 assert c.min()>0 and u.max()<1.001 and u.isfinite().all()
 return u
def read(x,r,ctrl=False):
 p=post(x);h=norm(r@T.T,dim=1);v=odds(p,h)
 return (p,v,odds(p,h.roll(1,-1))) if ctrl else (p,v)
ph=[read(x,r,True) for x,r in zip(P[:,0].split(8),R.split(8))];B,C,H=[t.cat(z) for z in zip(*ph)];del ph
mass=C.sum(1,keepdim=True);L=t.arange(1328,device='cuda');val=[];diag=[]
a=B[0,:51].double();a=a/a.sum();h=norm((R[:1]@T[:51].T).double(),dim=1);e=(odds(a[None],h)-a/((h[0].T@h[0]).square()@a)).abs().max();assert e<1e-10
err=(read(P[:1,0],R[:1])[1]-C[0]).abs().max();assert err<1e-4
for i,q in enumerate(Q):
 a,b=read(q[None,0],S[i:i+1]);a=a[0];dd=B@a;score=C@a
 sc=t.stack([dd,score,H@a,dd*mass[:,0],score/mass[:,0],B@b[0]]);assert sc.min()>0
 o=sc.topk(len(L)).indices;src=int(I[i//32])*16+(i//2)%16
 def ap(o):
  v=(o//16==src//16).float();return (v*v.cumsum(1)/(L[:o.shape[1]]+1)).sum(1)/v.sum(1)
 val.append(t.stack([ap(o),ap(o[o!=src].view(len(sc),-1))]))
 p=L[(L//16==src//16)&(L!=src)];n=L[L//16!=src//16];Z=sc.double().log();z,j=Z[0,n].sort();u=Z[0,p];l=t.searchsorted(z,u).clamp(1,len(n)-1);hi=z[l];lo=z[l-1];ok=(hi>u)&(lo<u)&(t.maximum(u-lo,hi-u)<np.log(1.05));w=((u-lo)/(hi-lo).clamp_min(1.e-14)).clamp(0,1)
 diff=Z[:,p]-t.lerp(Z[:,n[j[l-1]]],Z[:,n[j[l]]],w[None]);diag.append(t.cat([ok.sum()[None],diff[:,ok].sum(1)]))
V=t.stack(val).reshape(-1,32,2,6);D=t.stack(diag).reshape(-1,32,7).sum(1);assert D[:,1].abs().max()<1.e-8
np.savez_compressed('p681.npz',v=V.cpu().numpy(),ids=I,d=D.cpu().numpy(),e=e.item(),err=err.item(),mass=mass.cpu().numpy());print('done')
