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
old=np.load('p948c.npz');test=[];panel=np.unique(W);rest=np.setdiff1d(np.arange(len(T)),panel);sets=[]
for ids in (panel,rest,np.arange(len(T))):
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
A=np.concatenate(sets[:2],axis=1)[:,np.argsort(np.r_[panel,rest])];cmp=sets[2];diff=abs(A-cmp);old_err=abs(A[:,W,y[:,None]]-old['single']);print('compare',old_err.max(),max(test),diff.max(),(diff>0).sum(),((A>=.5)!=(cmp>=.5)).sum());assert old_err.max()==0 and max(test)<2e-5
ok=A.min(0)>=.5;mask=t.from_numpy(ok[:,y].T.copy()).cuda();best=VQ.masked_fill(~mask[:,None,:],-t.inf).amax(-1);rank=(VQ>best[:,:,None]).sum(-1)+1;assert t.all(rank[:,0].le(32)==t.from_numpy((old['single'].min(0)>=.5).any(1)).cuda())
np.savez_compressed('p974c.npz',maxerr=diff.max(),changed=(diff>0).sum(),threshold=((A>=.5)!=(cmp>=.5)).sum(),olderr=old_err.max(),maskcmp=np.packbits(cmp.min(0)>=.5,axis=0),idx=idx,y=y,code=sha(__file__),ref=sha('p948c.npz'),rank=rank.cpu().numpy(),counts=ok.sum(0),good=np.packbits(ok,axis=0),elapsed=time.time()-start,peak=t.cuda.max_memory_allocated(),err=test);print('done')
