import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p902.npz');ref=np.load('p897.npz');assert sha('features871.bin')==str(cap['old'])==str(ref['cache']) and sha('f902.bin')==str(cap['sha']);assert np.array_equal(ref['y'],y)
Q=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[N:,:3072]
P=t.from_numpy(np.memmap('f902.bin',mode='c',dtype='<f4').reshape(N,-1)[:,:3072].copy()).cuda().view(N,6,512)
a=np.load('p908.npz');assert str(a['old'])==str(cap['old']) and sha('q908.bin')==str(a['sha'])
qset=np.memmap('q908.bin',mode='c',dtype='<f4').reshape(len(y),-1)
A,B=[t.empty(N,len(T),device='cuda') for _ in range(2)]
for j in range(0,N,32):
 for i,h in enumerate((A,B)):h[j:j+32]=post(P[j:j+32,2+i].contiguous())
print('index',N)
def perm(x,y):return ((x[0]*y[1]+x[1]*y[0])*.5).sqrt()
def score(row):
 assert len(row)==3079
 u=post(t.from_numpy(row[:3072]).reshape(6,512).cuda());x=u@A.T;z=u@B.T
 v=(x[2:4]+z[2:4])*.5;D=perm(x[2:4],z[2:4]);rep=(v[0]*v[1]).sqrt();diff=(x[2]-z[2])*(x[3]-z[3])*.25
 check=(D.square()-rep.square()+diff).abs().max();assert t.equal(D,perm(z[2:4],x[2:4]))
 return t.stack([D,rep,v.mean(0),perm(x[4:],z[4:]),(x[1]+z[1])*.5]).cpu(),check.item()
S=np.lib.format.open_memmap('scores909.npy',mode='w+',dtype='<f4',shape=(len(y),5,N));err=[]
for i,q in enumerate(qset):
 z,e=score(q);S[i]=z.numpy();err.append(e)
 if i%200==0:print(i)
S.flush();assert max(err)<1e-6 and np.isfinite(S).all()
np.savez_compressed('p909.npz',scores=sha('scores909.npy'),parent=sha('p908.npz'),code=sha(__file__),err=err);print('done')
