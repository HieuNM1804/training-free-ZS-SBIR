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
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])



b=np.load('p934.npz');assert np.array_equal(b['idx'],idx);W=b['tops'][:,0].astype('int64');group=np.array([int(hashlib.sha256(b'42'+v.tobytes()).hexdigest()[-1],16)%2 for v in H.cpu().numpy()]);assert len(group)==N
ref=np.load('p948.npz');assert np.array_equal(group,ref['group']) and np.array_equal(W,ref['W'])
seen={}
for i,v in enumerate(H.cpu().numpy()):assert seen.setdefault(hashlib.sha256(v.tobytes()).digest(),group[i])==group[i]
VQ=t.stack([90*(t.from_numpy(x).view(6,512).cuda()[[5,3]]@T.T) for x in Q]);assert np.array_equal(VQ[:,0].topk(32).indices.cpu().numpy(),W)
S=t.stack([(post(t.from_numpy(x).view(6,512).cuda())@H.T)[[5,3]].cpu() for x in Q]);print('scores frozen');old=np.load('p948c.npz');test=[];panel=np.unique(W);rest=np.setdiff1d(np.arange(len(T)),panel);sets=[]
for ids in (panel,rest):
 tables=[]
 for side in (0,1):
  keep=group==side;lab=labs[keep];n=200 if k else len(lab);rows=[];C=len(np.unique(y));r=t.arange(1,n+1,device='cuda');ph=H[keep]
  for i in range(0,len(ids),128):
   z=ph[:,ids[i:i+128]].T.contiguous().cpu();order=((1+z)*.5).clamp(t.finfo(t.float32).eps,1.).topk(n).indices;g=lab[order].cuda();vals=[]
   for c in range(C):
    h=(g==c).float();vals.append((h.cumsum(1)*h/r).sum(1)/h.sum(1).clamp_min(1))
   d=t.stack(vals,1).cpu();rows.append(d)
   if i%2048==0:
    kd=metrics.evaluate_batch([(z[0],i%C)],lab,200 if k else 0,200 if k else 100);test.append(float(abs(kd[0,0]-d[0,i%C])))
  tables.append(t.cat(rows).numpy());print('side',side,round(time.time()-start,2))
 sets.append(np.array(tables))
A=np.concatenate(sets,axis=1)[:,np.argsort(np.r_[panel,rest])];assert np.array_equal(A[:,W,y[:,None]],old['single']);G=A>=.5;ref=np.load('p974c.npz');assert np.array_equal(np.packbits(G.all(0),axis=0),ref['good']);M=[];L=[];B=[];P=[];U=[];V=[]
prob=VQ.double().softmax(-1)
for side in [0,1]:
 ge=t.from_numpy(G[1-side]).cuda();cnt=ge.sum(0).double();assert cnt.min()>0
 M.append((prob@ge.double()/cnt).cpu().numpy());sing=t.stack([prob[:,:,j].amax(-1)for j in ge.T],-1);U.append(sing.cpu().numpy());V.append((sing/cnt).cpu().numpy());keep=group==side;lab=labs[keep];P.append(t.bincount(lab).numpy());n=200 if k else len(lab);d=[];ap=[]
 for j,x in enumerate(S):
  z=x[:,keep];r=((1+z)*.5).clamp(t.finfo(t.float32).eps,1.).topk(n).indices;g=lab[r];h=(g==int(y[j])).double();c=h.sum(1,True).clamp_min(1);r=t.arange(1,n+1);b=(h.cumsum(1)*h/r).sum(1)/c[:,0];w=(h/r/c).flip(1).cumsum(1).flip(1)*(1-h);l=t.zeros(2,C,dtype=t.float64).scatter_add_(1,g.long(),w);assert (l.sum(1)+b-(h.sum(1)>0).double()).abs().max()<1e-8;d.append(l.numpy());ap.append(b.numpy())
  if j in (0,len(y)-1):
   kd=metrics.evaluate_batch([(v,int(y[j])) for v in z],lab,200 if k else 0,200 if k else 100);test.append(float(abs(kd[:,0]-b).max()))
 L.append(d);B.append(ap)
assert max(test)<2e-5
np.savez_compressed('p977.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p974c.npz'),mass=M,loss=L,ap=B,top=U,normtop=V,prev=P,err=test,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
