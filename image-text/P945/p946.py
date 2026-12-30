import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
import time
start=time.perf_counter();idx=meta['idx'];sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p930.npz');assert np.array_equal(idx,cap['idx'])
with open('local930.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(cap['sha'])
U=np.memmap('local930.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)
r=t.arange(49,device='cuda');xy=t.stack([r//7,r%7],1);d=xy[:,None]-xy[None,:];exp=(7-d.abs()).prod(-1)/(49*48);exp.fill_diagonal_(0)

def gram(z):
 n=z.shape[-2];e=1-t.eye(n,device=z.device);m=(z@z.transpose(-1,-2))*e;v=m.sum(-1,True)
 u=e*(m-(v+v.transpose(-1,-2))/(n-2)+v.sum(-2,True)/((n-1)*(n-2)))
 return t.nn.functional.normalize(u.flatten(-2),dim=-1)
shifts=sorted([(a,b)for a in range(-2,3)for b in range(-2,3)if (a+b)%2==0 and a*a+b*b<=4],key=lambda z:z[0]**2+z[1]**2)
parts=[]
for i,j in shifts:
 u=xy+t.tensor([i,j],device='cuda');mask=((u>=0)&(u<7)).all(1);ix=r[mask];jx=u[mask,0]*7+u[mask,1];assert ((ix-jx)%2==0).all()
 parts.append([(ix[ix%2==b],jx[ix%2==b])for b in (0,1)])



def build(photos):
 gen=t.Generator().manual_seed(42);bank=[]
 for (ci,cj),(ti,tj) in parts:
  a=gram(photos[:,cj]);b=gram(photos[:,tj]);p=t.randperm(len(tj),generator=gen)
  shuffle=b.view(len(b),len(tj),len(tj))[:,p,:][:,:,p].flatten(1)
  bank.append((ci,ti,a,b,shuffle))
 return bank
def query(x,bank):
 pairs=[]
 for ci,ti,a,b,sh in bank:
  z=gram(x[ti]);pairs.append(t.stack([a@gram(x[ci]),b@z,sh@z]))
 X,V,H=t.stack(pairs,-1).unbind(0);m,j=X.max(1);pick=lambda a,b:a.gather(1,b[:,None]).squeeze(1)
 tt=pick(V,j);e=[];F=t.zeros_like(V)
 for i in [1,5]:
  u=V[:,i:i+4];u=u-u.mean(1,True);e.append(pick(u,X[:,i:i+4].argmax(1)));F[:,i:i+4]=u
 return t.stack([tt,pick(F,j),sum(e)/2,m,V[:,0],pick(H,j)])
grid=lambda z:t.from_numpy(z[...,3072:]).reshape(-1,2,49,768)[:,0].contiguous().cuda()
bank=build(grid(U[:N]));t.cuda.synchronize();built=time.perf_counter();S=[]
for i in range(len(idx)):S.append(query(grid(U[N+i])[0],bank).cpu())
S=t.stack(S);assert S.isfinite().all();elapsed=time.perf_counter()-built;print('scores frozen',S.shape,elapsed)

# Hindsight evaluator only: all pairs already scored, all duplicates kept.
from experiments.one_sketch.evaluate import INPUT,data
classes=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)])
def paths(mode,key):
 z=sorted(map(Path,data.collect_paths(INPUT,classes,mode)[0]));assert hashlib.sha256(chr(10).join(x.relative_to(INPUT).as_posix()for x in z).encode()).hexdigest()==meta[key];return z
ps=paths('photo','psha');qs=paths('sketch','qsha');assert len(ps)==N
lookup={(x.parent.name,x.stem):i for i,x in enumerate(ps)};labels=np.load('labels.npz');lab=t.from_numpy(labels['p']);y=labels['q'];out=[];src=[]
for row,index in enumerate(idx):
 q=qs[index];j=lookup.get((q.parent.name,q.stem.rsplit('-',1)[0]),-1);src.append(j)
 if j<0:out.append(np.full((6,3),np.nan));continue
 assert lab[j]==int(y[row]);same=lab==int(y[row]);neg=S[row,:,~same];same[j]=False;pos=S[row,:,same];v=S[row,:,j:j+1]
 def pct(x,ref):
  b=ref.sort(1).values;z=x.contiguous();return ((t.searchsorted(b,z)+t.searchsorted(b,z,right=True)).double()*.5/b.shape[1]).mean(1)
 out.append(t.stack([pct(v,pos),pct(v,neg),pct(pos,neg)],1).numpy())
np.savez_compressed('p946.npz',code=sha(__file__),ref=sha('p930.npz'),idx=idx,y=y,sources=src,stats=out,elapsed=elapsed,built=built-start,peak=t.cuda.max_memory_allocated(),gpu=t.cuda.get_device_name(),torch=str(t.__version__),score_sha=hashlib.sha256(S.numpy().tobytes()).hexdigest());print('done')
