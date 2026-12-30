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



def one(x):
 q=t.from_numpy(x).view(6,512).cuda();return (post(q)@H.T)[[3,5]].cpu()
S=t.stack([one(x)for x in Q]);assert S.min()>0
b=np.load('p931b.npz');y=b['y'];label=np.load('labels.npz')['p'];results=[];eps=np.array([0,.05,np.log(2),np.log(10)]);replay=[]
def bound(s,z,mask,h,e):
 u,v=(np.sort(s[m].astype('f8'))[::-1]for m in (mask,~mask));i=np.arange(1,len(u)+1);zz=-((v.astype('f4')+1)*.5);w=-((u.astype('f4')+1)*.5)
 a=i+np.minimum(np.searchsorted(-v,-u*np.exp(e)),np.searchsorted(zz,w));d=i+np.maximum(np.searchsorted(-v,-u*np.exp(-e),'right'),np.searchsorted(zz,w,'right'))
 lo=(d<=cut).sum();hi=(a<=cut).sum();assert lo<=h<=hi
 A=np.r_[0,(i/a).cumsum()/i];opt=lo+A[lo:hi+1].argmax();return [A[opt],A[h:hi+1].max(),A[hi],lo,hi,opt]
for j,X in enumerate(S):
 row=[];mask=label==y[j]
 for r,s in enumerate(X):
  z=(s+1)*.5;order=z.topk(cut).indices.numpy();hit=mask[order];h=hit.sum();ap=(hit*hit.cumsum()/np.arange(1,cut+1)).sum()/max(h,1);replay.append(abs(b['ap'][j,3+2*r]-ap));a=np.array([bound(s.numpy(),z,mask,h,e)for e in eps]);assert a[:,1].min()>=ap-1e-8 and (np.diff(a[:,0])>=-1e-8).all();row.append(np.r_[ap,h,a.flatten()])
 results.append(row)
assert max(replay)<1e-5
np.savez_compressed('p1011.npz',y=y,idx=idx,ref=sha('p931b.npz'),code=sha(__file__),O=results,err=replay,eps=eps,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
