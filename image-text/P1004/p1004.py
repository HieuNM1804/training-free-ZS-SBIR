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



from scipy.spatial import cKDTree
A=t.from_numpy(V[:N,:512].copy()).cuda();G=t.empty_like(H)
for i in range(0,N,32):G[i:i+32]=post(A[i:i+32])
def one(x):
 q=t.from_numpy(x).view(6,512).cuda();p=post(q);s=p@H.T;o=p@G.T
 return t.stack([q[3]@F.T,s[3],q[0]@A.T,o[0],s[0],o[3],s[5]]).cpu()
S=t.stack([one(x)for x in Q]);assert S.isfinite().all();print('frozen')
a=np.load('p1003.npz');y=a['y'];lab=t.from_numpy(np.load('labels.npz')['p']);assert np.array_equal(idx,a['idx']);rows=[];err=[]
for j,x in enumerate(S):
 z=((1+x)*.5).clamp(t.finfo(t.float32).eps,1);r=z.topk(N).indices;h=(lab[r]==int(y[j])).double();u=z.topk(200).indices;f=(lab[u]==int(y[j])).double();ap=lambda v:(v.cumsum(1)*v/t.arange(1,v.shape[1]+1)).sum(1)/v.sum(1).clamp_min(1)
 first=h.argmax(1)+1;full=ap(h);short=ap(f);err.append(abs((short if k else full).numpy()-a['stats'][j,:7]).max());rows.append(t.stack([first,h.sum(1),f.sum(1),h[:,:200].sum(1),full,short],1).numpy())
assert max(err)<1e-8
np.savez_compressed('p1004.npz',code=sha(__file__),ref=sha('p1003.npz'),idx=idx,y=y,stats=rows,err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated(),size=N);print('done')
