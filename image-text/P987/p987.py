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
# P931b fixes only which measured pairs to audit. No class goes to probe.
ref=np.load('p931b.npz');assert np.array_equal(idx,ref['idx']);perm=t.randperm(len(T),generator=t.Generator().manual_seed(42)).cuda();O=[];err=[]
def probe(q,p):
 a,b=(90*(q@T.T)).double(),(90*(p@T.T)).double();joint=(a+b).softmax(-1);d=a-b
 def var(x):return (joint*(x-(joint*x).sum(-1,True)).square()).sum(-1)
 concentration=joint.square().sum(-1);scale=(1-concentration)*d.var(-1,unbiased=True);assert (scale>0).all();raw=var(d);null=var(d[:,perm]);cos=(p*q).sum(-1)
 return t.stack([-raw/scale,-raw,1-concentration,-null/scale,cos,(a.softmax(-1)*b.softmax(-1)).sum(-1)],-1).cpu().numpy()
for j,x in enumerate(Q):
 row=[];vec=t.from_numpy(x).view(6,512).cuda()
 for h in (0,1):
  r=ref['R'][j,h];ids=r[:3].astype(int)
  if ids[0]<0:row.append(np.zeros((3,6)));continue
  v=probe(vec[[3+2*h]],F[ids]);err.append(abs(v[:,-1]-np.exp(r[3:])).max());row.append(v)
 O.append(row)
assert max(err)<1e-4 and np.isfinite(O).all()
np.savez_compressed('p987.npz',code=sha(__file__),ref=sha('p931b.npz'),idx=idx,y=ref['y'],O=O,err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
