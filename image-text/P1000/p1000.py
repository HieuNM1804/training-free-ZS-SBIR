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
 q=t.from_numpy(x).view(6,512).cuda();return t.stack([q[3]@F.T,(post(q)@H.T)[3]]).cpu()
S=t.stack([one(x)for x in Q]);print('frozen')
a=np.load('p998.npz');b=np.load('p961.npz');L=np.load('labels.npz');lab=L['p'];y=L['q'];rng=np.random.default_rng(42);out=[];err=[];offset=0;cases=[]
assert all(np.array_equal(idx,t0['idx']) and np.array_equal(y,t0['y'])for t0 in (a,b))
for j,X in enumerate(S):
 Z=((X+1)*.5).clamp(t.finfo(t.float32).eps,1);g=Z.numpy();order=Z.topk(cut).indices.numpy();pos=np.flatnonzero(lab==y[j]);neg=lab!=y[j];ids=rng.choice(pos,min(64,len(pos)),replace=False);n=int(a['n'][j]);pairs=a['pairs'][offset:offset+n].astype(int);offset+=n;keep=np.isin(ids,pairs[:,0]);assert keep.sum()==n and np.array_equal(ids[keep],pairs[:,0]);row=[];case=[]
 for i,o in enumerate(order):
  h=lab[o]==y[j];H=h.sum();rank=np.full(N,cut+1);rank[o]=np.arange(1,cut+1);r=rank[ids];d=r<=cut;w=d/(r*max(1,H));R=np.where(h)[0]+1;ap=(np.arange(1,H+1)/R).sum()/max(1,H);err.append(abs(ap-b['ap'][j,[2,0][i]]));
  u,v=g[i],g[1-i];x=u[neg];z=v[neg];above=x>u[ids,None];strict=(above&(z<v[ids,None])).sum(1);tied=((x==u[ids,None])&(rank[neg]<r[:,None])).sum(1);loss=w*(above.sum(1)+tied);harm=w*strict;assert np.all(strict[keep]>0);assert (u[pairs[:,i+1]]>u[ids[keep]]).all();assert (v[pairs[:,i+1]]<v[ids[keep]]).all();row.append([ap,H,len(ids),keep.sum(),d.sum(),(d&keep).sum(),loss.sum(),loss[keep].sum(),harm.sum(),harm[keep].sum(),w[keep].sum(),(w*tied).sum(),len(pos)])
  case.append(r[keep])
 out.append(row);cases.append(np.array(case).T)
assert max(err)<1e-5 and offset==len(a['pairs'])
np.savez_compressed('p1000.npz',code=sha(__file__),ref=sha('p998.npz'),idx=idx,y=y,stats=out,ranks=np.concatenate(cases),err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
