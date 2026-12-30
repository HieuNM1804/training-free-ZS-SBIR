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
 return t.stack([q[3]@F.T,s[3],q[0]@A.T,o[0],s[0],o[3]]).cpu()
S=t.stack([one(x)for x in Q]);assert S.isfinite().all();print('frozen')
b=np.load('p961.npz');L=np.load('labels.npz');lab=L['p'];y=L['q'];assert np.array_equal(idx,b['idx']);rows=[];err=[]
for j,X in enumerate(S):
 Z=((X+1)*.5).clamp(t.finfo(t.float32).eps,1);order=Z.topk(cut).indices.numpy();pos=np.where(lab==y[j])[0];neg=lab!=y[j];row=[]
 for o in order:
  rank=np.full(N,cut+1);rank[o]=np.arange(1,cut+1);r=rank[pos];d=r<=cut;w=d/(r*max(d.sum(),1));cnt=np.cumsum(neg[o])[r.clip(max=cut)-1];row.append((1.-w@cnt if d.any() else 0.,w,cnt,rank))
 ap=np.array([x[0] for x in row]);err.append(abs(ap[:3]-b['ap'][j,[2,0,1]]).max());a,u,v,r=row[1];out=[]
 for h in (5,3,4):
  f,w,z,t0=row[h];m=(w*u)>0;g=(u+w)*m/2;fix=g@(v-z);scale=((u-w)*m/2)@(v+z);turn=(u*~m)@v-(w*~m)@z;zero=int(a==0)-int(f==0);assert abs(f-a-fix-scale-turn-zero)<1e-9;out.append([fix,scale,turn,zero])
 rows.append([*ap,*np.ravel(out)])
assert max(err)<1e-5
np.savez_compressed('p1001.npz',idx=idx,y=y,ref=sha('p961.npz'),code=sha(__file__),rows=rows,err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
