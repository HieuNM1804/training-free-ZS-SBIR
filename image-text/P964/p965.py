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
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)
import time
start=time.time();m=np.load('p964.npz');b=np.load('p931b.npz');assert str(m['ref'])==str(cap['sha']) and np.array_equal(m['idx'],b['idx'])
with open('read964.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(m['sha'])
Z=np.memmap('read964.bin',mode='c',dtype='<f4').reshape(N+len(y),-1);B=Z[:,3072:].reshape(len(Z),2,2053);checks=B[:,:,2048:];print('control errors',abs(checks[:,:,:4]).max((0,1)), 'cos',checks[:,:,4].mean(0));assert abs(checks[:,:,:4]).max()<.002
# Retrospective measurement on preselected triplets only. No new ranking.
def vec(row,h):return t.cat([t.from_numpy(Z[row,:3072]).view(6,512)[3+2*h:4+2*h],t.from_numpy(B[row,h,:2048]).reshape(4,512)]).cuda()
out=[];delta=[];quality=[]
for j in range(len(y)):
 trip=[];diff=[]
 for h in (0,1):
  r=b['R'][j,h];ids=r[:3].astype('int64');Q=vec(N+j,h);U=t.stack([vec(max(int(i),0),1)for i in ids]);u=post(U.view(-1,512)).reshape(3,5,-1);q=post(Q);score=q@u.transpose(1,2);trip.append(score.cpu().numpy());diff.append((Q[1:]*Q[0]).sum(-1).cpu().numpy());
  if ids[0]>=0:quality.append(abs(score[:,0,0].cpu().numpy()-np.exp(r[3:])).max())
 out.append(trip);delta.append(diff)
print('replay max',max(quality));assert max(quality)<1e-4
np.savez_compressed('p965.npz',idx=idx,y=y,code=sha(__file__),ref=sha('p964.npz'),b=sha('p931b.npz'),scores=out,delta=delta,checks=checks,err=quality,elapsed=time.time()-start,peak=t.cuda.max_memory_allocated());print('done')
