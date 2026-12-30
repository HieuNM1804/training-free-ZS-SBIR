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
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)[:,:3072];Q=V[N:];F=t.from_numpy(V[:N,2560:].copy()).cuda();H=t.empty(N,len(T),device='cuda')
for i in range(0,N,32):H[i:i+32]=post(F[i:i+32])

cap=np.load('p930.npz');assert str(cap['ref'])==sha('features871.bin')
with open('local930.bin','rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==str(cap['sha'])
U=np.memmap('local930.bin',mode='c',dtype='<f4').reshape(N+len(y),-1)
D=t.from_numpy(U[:,3072:]).reshape(-1,2,49,768).cuda();r=t.arange(49,device='cuda');xy=t.stack([r//7,r%7],1);d=xy[:,None]-xy[None,:];exp=(7-d.abs()).prod(-1)/(49*48);exp.fill_diagonal_(0)
def score(x,b):
 a,j=(x@b.transpose(-1,-2)).max(-1);match=xy[j];hit=((match[...,None,:]-match[...,None,:,:])==d).all(-1);distinct=j[...,None]!=j[...,None,:];e=exp*distinct;g=(hit & distinct).float()
 return t.stack([(g-e).sum((-1,-2))/2352,g.sum((-1,-2))/2352,a.mean(-1)],-1)
# brackets
A=[];R=[];O=[];G=t.Generator().manual_seed(42)
def bracket(s,c):
 g=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.);ix=g.topk(N).indices;hit=labs[ix]==c;p=ix[:cut][hit[:cut]];b=ix[~hit];j=t.searchsorted(-g[b],-g[p])-1;l=t.searchsorted(-g[b],-g[p],right=True);h=(j>=0)&(l<len(b));u=b[j.clamp_min(0)];v=b[l.clamp_max(len(b)-1)];a=s[p].log();r=s[u].log();z=s[v].log();h=h&(r-a<=.05)&(a-z<=.05)&(r>a)&(a>z)
 if not h.any():return [-1,-1,-1,0.,0.,0.],np.zeros((3,2,4))
 i=t.where(h)[0][0];ids=t.stack([p[i],u[i],v[i]]);B=D[ids];q=D[N+row];sc=score(q,B);sh=score(q,B[:,:,t.randperm(49,generator=G)])
 return [*ids.tolist(),a[i].item(),r[i].item(),z[i].item()],t.cat([sc,sh[...,:1]],-1).cpu().numpy()
for row,x in enumerate(Q):
 q=t.from_numpy(x).view(6,512).cuda();s=(post(q)@H.T).cpu();A.append(evaluate(s,int(y[row]))[0].numpy());pairs=[bracket(s[j],int(y[row]))for j in (3,5)];R.append([r[0]for r in pairs]);O.append([r[1]for r in pairs])
np.savez_compressed('p931b.npz',y=y,idx=idx,code=sha(__file__),ref=sha('p930.npz'),ap=A,R=R,O=np.array(O,dtype='f4'));print('done')
