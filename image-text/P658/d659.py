import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)

I=np.arange(k,83,2);q=post(R[k::2].reshape(-1,512));g=post(G[k::2].reshape(-1,512));x=t.cat([q,g]);u=R[1-k::2];a=post(u[:,:,0].reshape(-1,512));b=post(u[:,:,1].reshape(-1,512));l=len(q)
F=t.nn.functional.normalize
def score(y):
 y=F(y);return y[:l]@y[l:].T
V=t.cat([a,b]).double();X=x.double();W=X@V.T;F0=W.norm(dim=1);N=F0[:l,None]*F0[l:];S=(W[:l]@W[l:].T)/N
D0=V.square().sum(0);diag=((X[:l]*D0)@X[l:].T)/N;off=S-diag
assert off.min()>-1e-9 and (S-score(x@V.float().T).double()).abs().max()<1e-4
plain=(X[:l]@X[l:].T)/N
d=(q@g.T).double().log();j=t.arange(l,device='cuda');i=t.arange(len(g),device='cuda');hit=(j[:,None]//32==i//16);pos=hit&(j[:,None]//2!=i)
D=t.stack([d,S,diag,off,off-diag,plain,N.log(),S*0],2);out=[]
for n in range(l):
 p=i[pos[n]];m=i[~hit[n]];y,ix=d[n,m].sort();r=d[n,p];o=t.searchsorted(y,r).clamp(1,len(m)-1);lo,hi=y[o-1],y[o];diff=D[n,p]-t.lerp(D[n,m[ix[o-1]]],D[n,m[ix[o]]],((r-lo)/(hi-lo).clamp_min(1e-9))[:,None]);a0=[]
 for eps in [1.05,1.01]:
  keep=(lo<r)&(r<hi)&(t.maximum(r-lo,hi-r)<np.log(eps));a0.append(t.cat([keep.sum()[None],diff[keep].sum(0)]))
 out.append(t.stack(a0))
V=t.stack(out).view(len(I),32,2,9).sum(1).cpu().numpy();np.savez_compressed('d659.npz',v=V,ids=I);print('done')
