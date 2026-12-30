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



B=T-T.mean(0);cov=B.T@B;Pmean=H@B
C=B.double().T@B.double();l=t.linalg.eigvalsh(C);assert l.min()>0;mu=l.mean();inv=t.linalg.inv(C);G=mu*inv;J=((G-t.eye(512,device='cuda'))@inv).float();G=G.float();check=(C@inv-t.eye(512,device='cuda')).abs().max().item();assert check<1.e-8
def one(x):
 q=t.from_numpy(x).view(6,512).cuda();u=q[3];prob=post(q);d=prob[3]@B;nn=(prob@H.T)[3];iso=nn+(d@J)@Pmean.T
 kd=lambda x:((1+x)*.5).clamp(t.finfo(t.float32).eps,1.)
 return t.stack([kd(u@F.T),(u@cov)@F.T,(d@G)@F.T,d@F.T,(u@G)@Pmean.T,u@Pmean.T,kd(iso),kd(nn)]).cpu()
S=t.stack([one(x)for x in Q]);print('frozen');L=np.load('labels.npz');labs=L['p'];y=L['q'];C=len(set(y));group=np.load('p948.npz')['group'];out=[]
for side in [0,1]:
 use=group==side;lab=labs[use];rows=[]
 for j,s in enumerate(S):
  pos=np.where(lab==y[j])[0];neg=np.where(lab!=y[j])[0];D=[]
  for g in s[:,use].numpy():
   pp=np.sort(g[pos]);a=np.searchsorted(pp,g[neg]);b=np.searchsorted(pp,g[neg],side='right');D.append(np.bincount(lab[neg],(a+b)*.5,minlength=C)/(len(pos)*len(neg)))
  rows.append(D)
 out.append(rows)
out=np.array(out);ref=np.load('p989.npz');err=abs(out[:,:,[0,1,3,5,7]]-ref['R']).max();print('check',err);assert err<1.e-7
ap=[]
for j,z in enumerate(S):
 scores=2*z[[0,6,7]]-1;ap.append(metrics.evaluate_batch([(v,int(y[j]))for v in scores],t.tensor(labs),200 if k else 0,200 if k else 100)[:,0].numpy())
np.savez_compressed('p990.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p989.npz'),R=out,ap=ap,err=err,check=check,eig=l.cpu().numpy(),elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
