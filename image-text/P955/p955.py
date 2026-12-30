import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
import time
start=time.time();sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();m=np.load('p952b.npz');idx=m['idx']
with open('map952.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(m['sha'])
Z=np.memmap('map952.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)
r=t.arange(49);groups=t.stack([r//7-3,r%7-3],1).abs().sort(1).values;g=(groups[None]==groups[:,None]).all(-1);proj=(t.eye(49)-g.float()/g.sum(1,True)).cuda();rng=t.Generator().manual_seed(42);perm=r.clone()
for a in groups.unique(dim=0):
 u=r[(groups==a).all(-1)];perm[u]=u[t.randperm(len(u),generator=rng)]
out=[];words=[];err=[];built=time.time();proj=proj.double()
for x in Z[N:]:
 q=t.from_numpy(x[:3072]).reshape(6,512).cuda()[[5,3]];v=(90*(q@T.T))[0];w=v.topk(32).indices;words.append(w.cpu());e=t.from_numpy(x[3072:3121]).cuda().double();a=t.from_numpy(x[3121:3170]).cuda().double();M=t.from_numpy(x[3170:]).reshape(49,512).cuda().double()
 U=proj@t.stack([a,M.norm(dim=-1),M@q[0].double()],1);G=proj-U@t.linalg.pinv(U);err.append((G@U).abs().max().item())
 res=t.stack([G@e,G@e[perm],e-e.mean(),proj@e])@M@T[w].double().T;out.append(t.cat([res,v[w][None].double()]).cpu())
r=np.load('p947b.npz');W=t.stack(words).numpy();assert np.array_equal(W,r['W']) and np.array_equal(idx,r['idx']) and max(err)<1e-8
np.savez_compressed('p955.npz',code=sha(__file__),ref=sha('p952b.npz'),idx=idx,W=W,stats=t.stack(out).numpy(),err=err,built=built-start,elapsed=time.time()-built,peak=t.cuda.max_memory_allocated());print('done')
