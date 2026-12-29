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
# Evaluator below sees only completed raw scores.
def terms(d,m,truth):
 o=((d+1)*.5).topk(m).indices;lab=labs[o];hit=lab==truth;rank=t.where(hit)[0]+1
 H=t.nn.functional.one_hot(lab,nc);H[:,truth]=0;neg=H.cumsum(0)[rank-1]
 seq=t.arange(1,len(rank)+1);assert (rank==seq+neg.sum(1)).all()
 return rank,neg,(seq.double()/rank).sum()/max(1,len(rank))
for i,x in enumerate(Q):
 w=post(x[0]);d=(A@w).cpu();f=(B@w).cpu();rec=[]
 for m in (N,200):
  a,r,h=terms(d,m,int(y[i]));b,v,g=terms(f,m,int(y[i]));c=min(len(a),len(b));l=t.arange(1,c+1).double();mx=max(1,len(a),len(b))
  part=(l/(a[:c]*b[:c]))@(r[:c]-v[:c]).double()/mx
  rest=((l/b[:c]).sum()-(l/a[:c]).sum())/mx
  assert abs(rest-part.sum())<1e-10
  rec.append([h.item(),g.item(),len(a),len(b),(g-h-rest).item(),*part.tolist()])
 rows.append(rec)
np.savez_compressed('d657.npz',v=rows,idx=idx,y=y);print('done')
