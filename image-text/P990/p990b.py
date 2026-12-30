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
U,Sv,Vh=t.linalg.svd(B.cpu().double(),full_matrices=False);l=Sv.square();mu=l.mean();eye=t.eye(512,dtype=t.double);Cf=(U*mu.sqrt())@Vh
check=max(float(q.abs().max()) for q in [Cf.T@Cf/mu-eye,U.T@U-eye,Vh@Vh.T-eye,(U*Sv)@Vh-B.cpu().double()]);print('svd',check,Sv.min().item());assert check<1e-8
U=U.cuda();Vh=Vh.cuda();Sv=Sv.cuda();W=mu.item()/Sv.square()-1;A=H.double()@U;PV=F.double()@Vh.T;mins=[]
def one(x):
 q=t.from_numpy(x).view(6,512).cuda();u=q[3];prob=post(q);d=prob[3]@B;nn=(prob@H.T)[3];qu=prob[3].double()@U;uv=u.double()@Vh.T;iso=nn.double()+(qu*W)@A.T;mins.append([float(iso.min()),float(iso.max()),float((iso.abs()>1).sum())])
 kd=lambda x:((1+x)*.5).clamp(t.finfo(t.float32).eps,1.)
 return t.stack([kd(u@F.T),(u@cov)@F.T,(qu/Sv)@PV.T,d@F.T,(uv/Sv)@A.T,u@Pmean.T,iso,kd(nn)]).cpu()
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
print('bounds',np.min(mins,0),np.max(mins,0));ap=[]
for j,z in enumerate(S):
 scores=2*z[[0,7]].float()-1;baseline=metrics.evaluate_batch([(v,int(y[j])) for v in scores],t.tensor(labs),200 if k else 0,200 if k else 100)[:,0];h=(t.tensor(labs)[z[6].topk(cut).indices]==int(y[j])).double();val=(h.cumsum(0)*h/t.arange(1,cut+1)).sum()/h.sum().clamp_min(1);ap.append([*baseline.tolist(),val.item()])
np.savez_compressed('p990b.npz',bounds=mins,idx=idx,y=y,code=sha(__file__),ref=sha('p989.npz'),R=out,ap=ap,err=err,check=check,eig=l.cpu().numpy(),elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
