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
R0=r.reshape(len(I),16,2,49,512);perm=t.randperm(512,device='cuda');runs=[];errors=[]
for block in [R0,R0.roll(-1,1),R0.roll(-1,0),R0[...,perm]]:
 b=orth(block.reshape_as(r));U,tri=t.linalg.qr(b[:,:48].transpose(1,2),mode='reduced');err=abs(b-(b@U)@U.transpose(1,2)).max();assert err<1.e-9 and tri.diagonal(dim1=1,dim2=2).abs().min()>1.e-12
 errors.append(err.item());runs.append((tok@U).square().sum(2))
scores=t.stack(runs,2);assert scores.min()>=0 and scores.max()<1.000001
# AP by word is post-hoc only. All gallery items, no query pairing for inference.
Y=t.as_tensor(I,device='cuda').repeat_interleave(32);L=t.arange(len(B),device='cuda');h=[]
for words,labels in zip(idx.split(64),Y.split(64)):
 o=B.T[words].argsort(2,descending=True);hit=(labels[:,None,None]==o//16).double();assert (hit.sum(2)==16).all();h.append((hit*hit.cumsum(2)/(L+1)).sum(2)/16)
ap=t.cat(h);d=ap[:,1:]-ap[:,:-1];lift=t.cat([scores[:,1:]-scores[:,:-1],(value[:,1:]-value[:,:-1])[:,:,None]],2).sign()*d[:,:,None]/2
rows=[]
for eps in (.1,.05):
 use=value[:,:-1]-value[:,1:]<=eps;rows.append(t.cat([use.sum(1,keepdim=True),(lift*use[:,:,None]).sum(1)],1))
np.savez_compressed('p694.npz',v=t.stack(rows).cpu().numpy(),err=errors,ids=I);print('done')
