import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N+1328
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])
Q=load('q');A=post(P[:N,0]);B=post(P[:N,3]);scale=B.norm(dim=1)/A.norm(dim=1);result=[];checks=[]
assert Q.shape==(len(y),4,512) and len(A)==N and len(B)==N

nc=len(t.unique(labs));rows=[]

# Reference summaries are used only for post hoc attribution.
D=t.stack([A@post(x[0]) for x in Q]).cpu();F=t.stack([B@post(x[0]) for x in Q]).cpu()
assert D.min()>0 and F.min()>0
shift=[]
for part in (R[::2],R[1::2]):
 H=post(part.reshape(-1,512));vals=(H@B.T).log()-(H@A.T).log();shift.append(vals.double().mean(0).cpu())
u,v=shift;raw=t.stack([(42*u+41*v)/83,u,v],1);center=raw.clone()
for j in range(nc):center[labs==j]-=raw[labs==j].mean(0)
tab=t.cat([raw,center],1);assert tab.isfinite().all()
def order(a,m,truth):
 o=((a+1)*.5).topk(m).indices;h=labs[o]==truth;r=t.where(h)[0]+1
 return o,h,r,(t.arange(1,len(r)+1).double()/r).sum()/max(1,len(r))
def mass(o,h,z):
 t0=t.zeros(N,dtype=t.float64);t0[o[~h]]=z[h.cumsum(0)[~h].clamp_max(len(z)-1)];return t0
for i,label in enumerate(y):
 rec=[]
 for m in (N,200):
  o,h,r,d=order(D[i],m,int(label));p,g,s,f=order(F[i],m,int(label));c=min(len(r),len(s));l=t.arange(1,c+1).double();mx=max(len(r),len(s),1)
  a=l/(r[:c]*s[:c])/mx;z=t.cat([a.flip(0).cumsum(0).flip(0),a.new_zeros(1)]);b=mass(o,h,z)-mass(p,g,z)
  assert abs(b.sum()-(l/s[:c]-l/r[:c]).sum()/mx)<1e-9
  bad=(-b).relu();good=b.relu();rec.append([d.item(),f.item(),good.sum().item(),bad.sum().item(),*(bad@tab).tolist(),*(good@tab).tolist()])
 rows.append(rec)
np.savez_compressed('d661.npz',v=rows,y=y,idx=idx,refcorr=t.corrcoef(raw.T).numpy());print('done')
