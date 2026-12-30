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
W=Cf.float().cuda()
r=B.norm(dim=1,keepdim=True);w=W.norm(dim=1,keepdim=True);O=[];ap=[];stats=[];err=[];baseline=np.load('p991.npz');print('start')
for j,D in enumerate([T,B*(w/r),W*(r/w),W]):
 if j:
  for i in range(0,N,32):H[i:i+32]=(90*(F[i:i+32]@D.T)).softmax(-1)
 S=[];word=[]
 for x in Q:
  q=t.from_numpy(x).view(6,512).cuda();z=post(q)[3] if j==0 else (90*(q[3]@D.T)).softmax(-1);score=(post(q)@H.T)[3] if j==0 else z@H.T;S.append((2*((1+score)*.5).clamp(t.finfo(t.float32).eps,1.)-1).cpu());word.append(int(z.argmax()))
 S=t.stack(S);O.append([word,H.argmax(1).cpu().tolist()]);print('frozen',j);stats.append(t.tensor([(S.min()),S.max()]).numpy());assert S.isfinite().all()
 L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];vals=[]
 for i,z in enumerate(S):vals.append(float(metrics.evaluate_batch([(z,int(y[i]))],labs,200 if k else 0,200 if k else 100)[0,0]))
 ap.append(vals)
 if j in (0,3):err.append(abs(np.array(vals)-baseline['ap'][:,1+(j==3)]).max());print('err',err)
assert max(err)<1e-5
np.savez_compressed('p992b.npz',code=sha(__file__),ref=sha('p991.npz'),idx=idx,y=y,ap=ap,q=np.array([x[0]for x in O],'uint16'),p=np.array([x[1]for x in O],'uint16'),stats=stats,err=err,rad=t.cat([r,w],1).cpu().numpy(),elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
