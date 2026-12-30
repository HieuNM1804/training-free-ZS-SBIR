import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])

import time
start=time.time();m=np.load('p952b.npz');assert str(m['ref'])==sha('features871.bin') and np.array_equal(m['idx'],idx)
with open('map952.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(m['sha'])
Z=np.memmap('map952.bin',mode='c',dtype='<f4').reshape(N+len(y),-1);E=t.from_numpy(Z[:N,3072:3121].copy()).cuda();A=t.from_numpy(Z[:N,3121:3170].copy()).cuda();M=t.from_numpy(Z[:N,3170:].copy()).reshape(N,49,512).cuda()
r=t.arange(49);groups=t.stack([r//7-3,r%7-3],1).abs().sort(1).values;g=(groups[None]==groups[:,None]).all(-1);proj=(t.eye(49)-g.float()/g.sum(1,True)).cuda();rng=t.Generator().manual_seed(42);perm=r.clone()
for a in groups.unique(dim=0):
 u=r[(groups==a).all(-1)];perm[u]=u[t.randperm(len(u),generator=rng)]
norm=lambda x:t.nn.functional.normalize(x,dim=-1)
def center(x):return norm(x@proj)
def raw(x):return norm(x-x.mean(-1,True))
mu=T.mean(0);d=(M@(H@T-mu).unsqueeze(-1)).squeeze(-1);o=(M@(T[H.argmax(1)]-mu).unsqueeze(-1)).squeeze(-1);bank=t.stack([center(d),center(d)[:,perm],center(A),center(E),center(o),raw(d)])
# Keep exactly the same photo-only map as a numerical control. No labels enter this loop.
def score(e,q):
 p=post(q)[0];joint=H*p;mass=joint.sum(-1,True);assert t.all(mass>0)
 target=joint@T;target=target/mass-mu
 pred=(M@target.unsqueeze(-1)).squeeze(-1);a=center(pred);ee=center(e)
 return t.stack([a@ee,a[:,perm]@ee,bank[2]@ee,bank[0]@ee,center(d-pred)@ee,raw(pred)@raw(e)])
t.cuda.synchronize();built=time.time();S=[]
for j in range(len(y)):
 e=t.from_numpy(Z[N+j,3072:3121]).cuda();q=t.from_numpy(Q[j]).view(6,512).cuda()[[3,5]];S.append(score(e,q).cpu())
 if j%200==0: print(j,round(time.time()-built,3))
S=t.stack(S);elapsed=time.time()-built;assert t.isfinite(S).all();print(S.shape,elapsed)
a=np.load('p931b.npz');b=np.load('p946.npz');assert all(np.array_equal(u['idx'],idx)and np.array_equal(u['y'],y)for u in (a,b));src=b['sources'];R=a['R'];J=t.from_numpy(R[:,:,:3].astype('int64'));O=[];out=[]
for i,j in enumerate(src):
 row=S[i];O.append(row[:,J[i]].permute(1,2,0).numpy());same=labs==int(y[i]);assert j>=0 and same[j];same[j]=False;v=row[:,j:j+1];pos=row[:,same];neg=row[:,labs!=int(y[i])]
 def pct(x,ref):
  b=ref.sort(1).values;z=x.contiguous();return ((t.searchsorted(b,z)+t.searchsorted(b,z,right=True)).double()*.5/b.shape[1]).mean(1)
 out.append(t.stack([pct(v,pos),pct(v,neg),pct(pos,neg)],1).numpy())
ref=np.load('p953.npz');err=max(abs(np.array(out)[:,3]-ref['stats'][:,0]).max(),abs(np.array(O)[...,3]-ref['O'][...,0]).max());assert err<1.e-5,err
np.savez_compressed('p954.npz',err=err,code=sha(__file__),ref=sha('p952b.npz'),source=sha('p946.npz'),ref2=sha('p931b.npz'),idx=idx,y=y,O=O,stats=out,elapsed=elapsed,built=built-start,peak=t.cuda.max_memory_allocated(),digest=hashlib.sha256(S.numpy().tobytes()).hexdigest());print('done')
