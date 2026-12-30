import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
import time
start=time.time()
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
idx=meta['idx']
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha'])
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])



b=np.load('p931b.npz');G=H.double();out=[];errs=[];coords=[]
def outputs(x):
 v=post(t.from_numpy(x).view(6,512).cuda());z=(v@H.T)[3];q=v[3].double();I=q.topk(32).indices;c=G*q;s=c.sum(1);u=s[:,None]-c[:,I];c[:,I]=0;L=s-c.max(1).values
 return ((1+t.cat([z[:,None],s[:,None],u,L[:,None]],1).T.contiguous().float().cpu())*.5).numpy(),I.cpu().numpy()
for j,x in enumerate(Q):
 Z,I=outputs(x);coords.append(I);mask=np.load('labels.npz')['p']==int(b['y'][j]);h=mask[t.from_numpy(Z[:-1]).topk(cut).indices.numpy()];a=(h*h.cumsum(1)/np.arange(1,cut+1)).sum(1)/h.sum(1).clip(min=1);errs.append(abs(a[0]-b['ap'][j,3]))
 A=Z[1];L=Z[-1];assert (L<=A).all();i=np.arange(1,mask.sum()+1)
 def counts(U,V,side):return i+np.searchsorted(np.sort(-V[~mask]),np.sort(-U[mask]),side)
 best=counts(A,L,'left');worst=counts(L,A,'right');lo=(worst<=cut).sum();hi=(best<=cut).sum();upper=np.r_[0,(i/best).cumsum()/i][lo:hi+1].max();assert upper>=a[1]-1e-7;out.append(np.r_[a,upper,lo,hi])
 if j%200==0:print(j,time.time()-start)
assert max(errs)<1e-5
np.savez_compressed('p1013.npz',y=b['y'],idx=idx,code=sha(__file__),ref=sha('p931b.npz'),elapsed=time.time()-start,peak=t.cuda.max_memory_allocated(),out=out,words=coords,err=errs);print('done')
