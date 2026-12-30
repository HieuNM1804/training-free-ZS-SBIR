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
ok=t.from_numpy(np.unpackbits(a['good'],axis=0,count=len(T)).astype(bool)).cuda();out=[];ties=[]
for f in ok.T:
 best=V[:,:,f].amax(-1,keepdim=True);out.append((V>best).sum(-1)+1);ties.append((V==best).sum(-1))
r=t.stack(out,2).cpu().numpy();ties=t.stack(ties,2).cpu().numpy();assert np.array_equal(a['rank'],r[np.arange(len(y)),:,y]);assert np.array_equal(ok.sum(0).cpu().numpy(),a['counts'])
np.savez_compressed('p975.npz',idx=idx,y=y,rank=r.astype('uint16'),ties=ties.astype('uint16'),code=sha(__file__),ref=sha('p974c.npz'),peak=t.cuda.max_memory_allocated(),elapsed=time.time()-start);print('done')
