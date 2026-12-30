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
def gram(z):
 m=z@z.transpose(-1,-2);m=m*(1-eye);v=m.sum(-1,keepdim=True);u=(m-(v+v.transpose(-1,-2))/47+v.sum(-2,keepdim=True)/(48*47))*(1-eye)
 return t.nn.functional.normalize(u.flatten(-2),dim=-1)
def relations(q,b):
 a,j=(q@b.transpose(-1,-2)).max(-1);v=b.gather(-2,j[...,None].expand(-1,-1,-1,768));u=gram(q);h=gram(v);p=t.randperm(49,generator=G);rand=h.view(-1,2,49,49)[:,:,p,:][:,:,:,p].flatten(-2)
 return t.stack([(u*h).sum(-1),(u*gram(b)).sum(-1),a.mean(-1),(u*rand).sum(-1)],-1)
O=np.zeros_like(A['O']);
for i,rr in enumerate(R):
 for j,r0 in enumerate(rr):
  if r0[0]>=0:O[i,j]=relations(D[N+i],D[r0[:3].astype('int64')]).cpu().numpy()
assert np.isfinite(O).all() and np.max(abs(A['O'][...,2]-O[...,2]))<.00001
np.savez_compressed('p932.npz',y=y,idx=idx,code=sha(__file__),ref=sha('p930.npz'),src=sha('p931b.npz'),ap=A['ap'],R=R,O=O);print('done')
