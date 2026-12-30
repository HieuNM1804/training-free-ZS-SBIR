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
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda()
ref=np.load('p931b.npz');m=np.load('p952b.npz');assert all(np.array_equal(r['idx'],idx)for r in (ref,m))
def probe(q,p):
 Q=post(q).double();P=post(p).double();x=Q*P;S=x.sum(-1);R=x/S[:,None];L=lambda x:x.clamp_min(1e-120).log();eq=lambda a:(R*L(a)).sum(-1)
 A=eq(P)-eq(R);B=eq(Q)-eq(R);C=eq(R);D=(P*L(P)).sum(-1);E=(Q*L(Q)).sum(-1)
 return t.stack([A,B,C,D,(q*p).sum(-1),S,E,(L(S)-A-B-C).abs()],1).cpu().numpy()
out=[];err=[]
for j,x in enumerate(Q):
 row=[];vec=t.from_numpy(x).view(6,512).cuda()
 for h in (0,1):
  r=ref['R'][j,h];ids=r[:3].astype(int)
  if ids[0]<0:row.append(np.zeros((3,8)));continue
  v=probe(vec[[3+2*h]].expand(3,-1),F[ids]);err.append(abs(v[:,5]-np.exp(r[3:])).max());row.append(v)
 out.append(row)
assert max(err)<1e-4 and np.isfinite(out).all()
np.savez_compressed('p1009.npz',code=sha(__file__),ref=sha('p931b.npz'),maps=sha('p952b.npz'),idx=idx,y=ref['y'],O=out,err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
