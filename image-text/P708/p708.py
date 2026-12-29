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

B=post(P[:,0]).double();q=Q[:,0].double();u=q.reshape(-1,16,2,512).flip(2).reshape_as(q);z=u-q
C=X.reshape(-1,50,512)[:,:49].double();f=norm(C.sum(1),dim=1);r=C-(C*f[:,None]).sum(2,keepdim=True)*f[:,None];assert (r.sum(1).abs().max()<1e-10)

# One query sketch, fixed CLIP text directions, remove both global axes.
plane=t.linalg.qr(t.stack([q,f],2),mode='reduced').Q
def orth(a):return a-(a@plane)@plane.transpose(1,2)
logits=90*(q.float()@T.T);value,idx=logits.topk(32);tok=norm(orth(T[idx].double()),dim=2)

e=(norm(orth(r),dim=2)@tok.transpose(1,2)).square();a=e.sum(1);b=(e/e.sum(2,True)).sum(1);sh=e.gather(1,t.rand_like(e).argsort(1));c=(sh/sh.sum(2,True)).sum(1);assert abs(sh.sum(1)-a).max()<1e-9
Y=t.as_tensor(I,device='cuda').repeat_interleave(32);L=t.arange(len(B),device='cuda');V=[];J=[]
for i in range(len(Y)):
 m=t.stack([t.ones_like(a[i]),a[i],b[i],c[i]]);m=m/m.sum(1,True);assert m.isfinite().all()
 h=m.argmax(1);g=B[:,idx[i]];u=t.cat([(B@post(Q[i,0]).double())[None],g[:,h].T,m@g.T]);o=u.argsort(1,descending=True);hit=(Y[i]==L[o]//16).double();V.append((hit*hit.cumsum(1)/(L+1)).sum(1)/16);J.append(t.cat([h.double(),value[i,0]-value[i,h]]))
np.savez_compressed('p708.npz',v=t.stack(V).cpu().numpy(),j=t.stack(J).cpu().numpy(),ids=I);print('done')
