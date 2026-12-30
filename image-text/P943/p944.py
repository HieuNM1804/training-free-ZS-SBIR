import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)
cap=np.load('p930.npz');assert str(cap['ref'])==sha('features871.bin')
with open('local930.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(cap['sha'])
U=np.memmap('local930.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)
D=t.from_numpy(U[:,3072:]).reshape(-1,2,49,768).cuda();r=t.arange(49,device='cuda');xy=t.stack([r//7,r%7],1);d=xy[:,None]-xy[None,:];exp=(7-d.abs()).prod(-1)/(49*48);exp.fill_diagonal_(0)

A=np.load('p931b.npz');R=A['R'];G=t.Generator().manual_seed(42);eye=t.eye(49,device='cuda')

# Each row in parts is the same color in both images for every possible alignment.
def gram(z):
 n=z.shape[-2];e=1-t.eye(n,device=z.device);m=(z@z.transpose(-1,-2))*e;v=m.sum(-1,True)
 u=e*(m-(v+v.transpose(-1,-2))/(n-2)+v.sum(-2,True)/((n-1)*(n-2)))
 return t.nn.functional.normalize(u.flatten(-2),dim=-1)
shifts=sorted([(a,b)for a in range(-2,3)for b in range(-2,3)if (a+b)%2==0 and a*a+b*b<=4],key=lambda z:z[0]**2+z[1]**2)
parts=[]
for i,j in shifts:
 u=xy+t.tensor([i,j],device='cuda');mask=((u>=0)&(u<7)).all(1);ix=r[mask];jx=u[mask,0]*7+u[mask,1];assert ((ix-jx)%2==0).all()
 parts.append([(ix[ix%2==b],jx[ix%2==b])for b in (0,1)])


# Offline control. All scores and alignments frozen before conditioning on labels.
rr=np.load('p943.npz');assert np.array_equal(R,rr['R']) and np.array_equal(rr['shifts'],shifts)
choices=rr['choices'];out=np.zeros(choices.shape,dtype='f4');self0=np.zeros_like(out);Y=t.from_numpy(y).long().cuda();C=len(set(y));counts=t.bincount(Y)
for b,(_, (ti,tj)) in enumerate(parts):
 for layer in (0,1):
  u=gram(D[N:,layer,ti,:]).double();sums=t.stack([u[Y==c].sum(0) for c in range(C)]);outside=(sums.sum(0)-sums)/(len(y)-counts[:,None]);assert t.isfinite(outside).all()
  a,h,s=np.where(choices[...,layer]==b);f=R[a,h,s].astype('int64');assert np.all(f>=0)
  m=gram(D[f,layer][:,tj,:]).double();out[a,h,s,layer]=(m*outside[Y[a]]).sum(1).cpu().numpy();self0[a,h,s,layer]=(m*u[a]).sum(1).cpu().numpy()
err=abs(self0-rr['O'][...,0]).max();print('max diff',err);assert err<2e-5
np.savez_compressed('p944.npz',code=sha(__file__),ref=sha('p943.npz'),idx=idx,y=y,donor=out,err=err);print('done')
