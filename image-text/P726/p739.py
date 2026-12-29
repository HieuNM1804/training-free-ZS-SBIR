import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N+1328
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])
f=np.load('fresh.npz');path=Path('q720.bin');assert str(f['h'])==hashlib.sha256(path.read_bytes()).hexdigest()
Q2=t.from_numpy(np.memmap(path,mode='c',dtype='<f4').reshape(-1,4,512)).cuda();Q=t.cat([load('q'),Q2]);labels=np.r_[y,f['y']];assert len(Q)==len(labels)

H=post(P[:N,0]);pi=H.argmax(1);ids=labs.cuda();out=[];checks=[];nc=int(ids.max())+1;one=t.nn.functional.one_hot(ids,nc).float();start=__import__('time').time()

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
n=len(T);ii=t.arange(n,device='cuda');nearest=[]
for r in ii.split(512):
 x=T[r]@T.T;x[t.arange(len(r),device='cuda'),r]=-t.inf;nearest.append(x.argmax(1).cpu().numpy())
nn=np.concatenate(nearest);_,groups=connected_components(csr_matrix((np.ones(n),(np.arange(n),nn)),shape=(n,n)),directed=False);sizes=np.bincount(groups);side=np.zeros(len(sizes),dtype='i8');ns=[0,0]
for j in np.argsort(-sizes,kind='stable'):
 l=int(ns[1]<ns[0]);side[j]=l;ns[l]+=int(sizes[j])
g=side[groups];assert (g[nn]==g).all() and min(ns)>.4*n
a=ii[g==0];b=ii[g==1];J=t.cat([a,b]);print(ns,len(sizes),sizes.max(),flush=True)
A=H[:,a].contiguous();B=H[:,b].contiguous();da=A.sum(1);db=B.sum(1);assert min(da.min(),db.min())>0
for i,q in enumerate(Q[:,1]):
 w=post(q);x=A@w[a];z=B@w[b];s=t.stack([H@w,x/da/w[a].sum(),z/db/w[b].sum(),x,z]);kd=((1+s)*.5).clamp(t.finfo(t.float32).eps,1.)
 pos=ids==int(labels[i]);bad=kd.masked_fill(pos[None],-1).topk(200).indices;c=one[bad].sum(1);assert (c.sum(1)==200).all();out.append(c.cpu().numpy().astype('u1'))
 if not i%500:print(i,flush=True)
np.savez_compressed('p739.npz',counts=np.stack(out),side=g.astype("u1"),nn=nn.astype("u2"),sizes=sizes,y=labels,idx=idx,extra=f['idx'],psha=meta['psha'],gallery=meta['gallery'],qsha=meta['qsha'],model=cache['sha'],part=hashlib.sha256(J.cpu().numpy().tobytes()).hexdigest());print('done')
