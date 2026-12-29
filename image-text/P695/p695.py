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

B=post(P[:,0]).double();q=Q[:,0].double()
C=X.reshape(-1,50,512)[:,:49].double();f=norm(C.sum(1),dim=1);r=C-(C*f[:,None]).sum(2,keepdim=True)*f[:,None];assert (r.sum(1).abs().max()<1e-10)

# One query sketch, fixed CLIP text directions, remove both global axes.
plane=t.linalg.qr(t.stack([q,f],2),mode='reduced').Q
def orth(a):return a-(a@plane)@plane.transpose(1,2)

# exact scalar log partition evaluated by a 1D table and linear interpolation
from scipy.special import hyp0f1,roots_jacobi
x=np.linspace(0.,4.01,65537);Z=np.log(hyp0f1(24.5,2025*x));a,w=roots_jacobi(128,23,23)
quad=np.log(np.exp(90*np.sqrt(x[::128,None])*a)@(w/w.sum()));qe=abs(Z[::128]-quad).max();assert qe<1e-9
z=t.tensor(Z,device='cuda');logits=q@T.double().T
p2=(plane.transpose(1,2)@T.double().T).square().sum(1)
Y=t.as_tensor(I,device='cuda').repeat_interleave(32);L=t.arange(len(B),device='cuda');src=16*Y+(t.arange(len(Y),device='cuda')%32)//2
rows=[];errs=[];words=[];val,idx=(q.float()@T.T*90).topk(32)
def score(v):
 assert (v.sum(1)-1).abs().max()<1e-6
 o=(v.double()@B.T).argsort(dim=1,descending=True);stats=[]
 for a in [o,o[o!=src[:,None]].reshape(len(o),-1)]:
  h=(a//16==Y[:,None]).double();c=h.cumsum(1);stats.append(t.stack([(h*c/(L[:a.shape[1]]+1)).sum(1)/h.sum(1),c[:,15],c[:,199],c.sum(1)],1))
 rows.append(t.stack(stats,1));words.append(v.gather(1,idx).diff(dim=1).sign())
score(post(Q[:,0]));score(post(Q[:,1]))
def read(e):
 x=((1+logits).square()+e)*(65536/4.01);i=x.long();assert x.max()<65536
 score(t.lerp(z[i],z[i+1],x-i).softmax(1))
perm=t.randperm(512,device='cuda');R0=r.reshape(len(I),16,2,49,512)
for block in [R0,R0[...,perm],R0.roll(-1,1)]:
 b=orth(block.reshape_as(r));U=t.linalg.qr(b[:,:48].transpose(1,2),mode='reduced').Q;errs.append(abs(b-(b@U)@U.transpose(1,2)).max().item())
 read(t.cat([(h.transpose(1,2)@T.double().T).square().sum(1) for h in U.split(16)]));print('block',flush=True)
read(48/510*(1-p2));read(0)
# Tie test is post-hoc and never changes the computed scores.
h=[]
for ids,labels in zip(idx.split(64),Y.split(64)):
 o=B.T[ids].argsort(2,descending=True);hit=(labels[:,None,None]==o//16).double();h.append((hit*hit.cumsum(2)/(L+1)).sum(2)/16)
gain=t.stack(words)*t.cat(h).diff(dim=1)[None]/2
stats=[]
for eps in [.1,.05]:
 use=val[:,:-1]-val[:,1:]<=eps
 stats.append(t.cat([use.sum(1,keepdim=True),(gain*use[None]).sum(2).T],1).reshape(len(I),32,-1).sum(1))
assert max(errs)<1e-9
v=t.stack(rows).reshape(len(rows),len(I),32,2,4);mid=(x[:-1]+x[1:])*.5;interp=np.max(np.abs((Z[:-1]+Z[1:])/2-np.log(hyp0f1(24.5,2025*mid))))
print('checks',qe,interp,max(errs),flush=True);assert interp<1.e-5
np.savez_compressed('p695.npz',v=v.cpu().numpy(),ids=I,checks=[qe,interp,max(errs)],ties=t.stack(stats).cpu().numpy());print('done')
