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
A=[];test=[];errs=[];inv=[];dd6=[]
for i,x in enumerate(Q):
 q=t.from_numpy(x).view(6,512).cuda();d6=post(q)[5];logits=q[[5,3]]@T.T;d=(90*logits).softmax(1)[0];w=t.from_numpy(W[i]).cuda();h=w.view(-1,2);s=d@H.T
 assert t.equal(logits.topk(32).indices[0],w) and (d[w][:-1]>=d[w][1:]).all()
 errs.append(float((d-d6).abs().max()));inv.append(int((d6[w][:-1]<d6[w][1:]).sum()));dd6.append(float(evaluate((d6@H.T)[None].cpu(),int(y[i]))[0,0]))
 l=H[:,h[:,0]].T;r=H[:,h[:,1]].T;g=d[h];z=t.cat([s[None],s[None]+(l-r)*g[:,1:],s[None]+(r-l)*g[:,:1]]).cpu().clamp(0.,1.)
 row=[];cnt=[];l,r=z[1:17],z[17:];truth=(labs==int(y[i]))[None];z=t.cat((l,r,t.where(truth,l,r),t.where(truth,r,l)))
 for side in (0,1,2):
  keep=group==side if side<2 else group>=0;lab=labs[keep];zz=z[:,keep];n=200 if k else len(lab);order=((zz+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(n).indices;hit=(lab[order]==int(y[i])).float();ap=(hit.cumsum(1)*hit/t.arange(1,n+1)).sum(1)/hit.sum(1).clamp_min(1);row.append(ap.numpy());cnt.append(hit.sum(1).numpy().astype('int16'))
  if i in (0,len(Q)-1):
   kd=metrics.evaluate_batch([(v0,int(y[i]))for v0 in zz],lab,200 if k else 0,200 if k else 100);test.append(float(abs(kd[:,0]-ap).max()))
 if i==0:counts=[]
 A.append(row);counts.append(cnt)
 if i%200==0:print(i,round(time.time()-start,2))
a=np.load('p948.npz');b=np.load('p947b.npz');A=np.array(A);assert np.array_equal(a['group'],group) and np.array_equal(A[:,:2,:32],a['A'][:,:,1:]) and np.array_equal(A[:,2,:32],b['A'][:,1:]) and max(test)<2e-5
np.savez_compressed('p951.npz',code=sha(__file__),ref=sha('p948.npz'),idx=idx,y=y,A=A,counts=counts,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated(),err=test);print('done')
