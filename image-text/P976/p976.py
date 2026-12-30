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
import time
start=time.time();sha=lambda s:hashlib.sha256(Path(s).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']);Q=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(meta['idx']),-1)[N:,:3072]
# Single-image forward for each of two readouts, labels accessed only after outputs are frozen.
def encode(x):return 90*(t.from_numpy(x).view(6,512).cuda()[[5,3]]@T.T)
V=t.stack([encode(x) for x in Q]);print('frozen',V.shape)
a=np.load('p974c.npz');y=a['y'];idx=a['idx'];C=len(a['counts']);assert np.array_equal(idx,meta['idx'])
ok=t.from_numpy(np.unpackbits(a['good'],axis=0,count=len(T)).astype(bool)).cuda();assert np.array_equal(ok.sum(0).cpu().numpy(),a['counts'])
M=ok.double();O=[];err=[];ties=[]
for x in V:
 p=x.double().softmax(-1);i=x.argsort(dim=1,descending=True,stable=True);z=x.gather(1,i);ties.append((z[:,[31,511]]==z[:,[32,512]]).cpu().numpy());u=p.gather(1,i)
 def band(lo,hi):return (u[:,lo:hi,None]*M[i[:,lo:hi]]).sum(1)
 m=t.stack([band(0,32),band(32,512),band(512,len(T))],1);err.append(float((m.sum(1)-p@M).abs().max()));O.append(m.cpu().numpy())
assert max(err)<1e-10
np.savez_compressed('p976.npz',idx=idx,y=y,counts=a['counts'],mass=O,err=err,ties=ties,code=sha(__file__),ref=sha('p974c.npz'),peak=t.cuda.max_memory_allocated(),elapsed=time.time()-start);print('done')
