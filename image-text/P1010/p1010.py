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
with open('map952.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(m['sha'])
Z=np.memmap('map952.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1);M=t.from_numpy(Z[:,3170:].copy()).reshape(-1,49,512).cuda();perm=t.randperm(512).cuda();sh=t.randperm(49).cuda();unit=lambda x:t.nn.functional.normalize(x,dim=-1)
arb=T[int(t.randint(len(T),(1,)))].expand(3,-1)
rank=t.arange(49,device='cuda')[:,None,None]
def curve(u):
 x=(u.argsort(-1,descending=True).argsort(-1).view(-1,1,7,7)<=rank).int()
 a=x[...,1:,:]*x[...,:-1,:];b=x[...,:,1:]*x[...,:,:-1];c=a[...,1:]*a[...,:-1];sum2=lambda x:x.sum((-1,-2))
 return sum2(x)-sum2(a)-sum2(b)+sum2(c)
check=curve(t.arange(49,device='cuda'));assert (check==1).all()
def probe(q,p,qm,pm):
 a=post(q);b=post(p);I=(a*b).argmax(1);Z=T[I]
 def maps(v,m):
  support=lambda z:((z-(z*v).sum(-1,True)*v)[:,None]*m).sum(-1)
  x=support(Z);return t.stack([x,x,support(arb),m.norm(dim=-1),-x],1)
 X=maps(q,qm);Y=maps(p,pm);Y[:,1]=Y[:,1,sh];D=-(curve(X)-curve(Y)).abs().sum(1).view(3,5)
 return t.cat([D,(q*p).sum(-1,keepdim=True),I[:,None],(a*b).sum(-1,keepdim=True)],1).cpu().numpy()
out=[];err=[]
for j,x in enumerate(Q):
 row=[];vec=t.from_numpy(x).view(6,512).cuda()
 for h in (0,1):
  r=ref['R'][j,h];ids=r[:3].astype(int)
  if ids[0]<0:row.append(np.zeros((3,8)));continue
  v=probe(vec[[3+2*h]].expand(3,-1),F[ids],M[N+j:N+j+1].expand(3,-1,-1),M[ids]);err.append(abs(v[:,-1]-np.exp(r[3:])).max());row.append(v)
 out.append(row)
assert max(err)<1e-4 and np.isfinite(out).all()
np.savez_compressed('p1010.npz',code=sha(__file__),ref=sha('p931b.npz'),maps=sha('p952b.npz'),idx=idx,y=ref['y'],O=out,err=err,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
