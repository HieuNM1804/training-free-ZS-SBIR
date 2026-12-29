import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,5,512)).cuda()
P=load('p');T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

from experiments.one_sketch.evaluate import INPUT,data
cs=data.UNSEEN_CLASSES;cl=[sorted(cs['sketchy_'+str(h+1)]) for h in (0,1)];names=cl[k];Q=load('q');sc=[]
A=post(P[:,0]);B=post(P[:,1]);C1=t.empty_like(A);C2=t.empty_like(A)
for i in range(0,N,128):
 sl=slice(i,i+128);r,h=A[sl].sort(descending=True,stable=True);u,v=B[sl].sort(descending=True,stable=True)
 C1[sl].scatter_(1,h,u);C2[sl].scatter_(1,v,r)
 assert t.equal(C1[sl].gather(1,h),u) and t.equal(C2[sl].gather(1,v),r)
for g in [A,C1,C2,B]:
 sc.append(t.stack([g@post(q[0]) for q in Q]).cpu());print('scored')
d,cp,co,f=sc;assert min(m.min() for m in sc)>0
official=t.stack([t.stack([evaluate(m[i:i+1],int(y[i]))[0,0] for i in range(len(y))]) for m in sc]).numpy()
Y=t.from_numpy(y);C=len(names);off=t.stack([t.where(Y==j)[0] for j in range(C)]);assert off.shape==(C,40)
def ranks(x):
 o=((x+1)*.5).topk(N).indices;hit=labs[o]==Y[:,None];return o,hit
od,hd=ranks(d);of,hf=ranks(f);X=[];aps=[]
for i in range(len(y)):
 r=t.where(hd[i])[0]+1;s=t.where(hf[i])[0]+1;l=t.arange(1,len(r)+1).double();w=l/(r*s)/len(l);z=t.cat([w.flip(0).cumsum(0).flip(0),w.new_zeros(1)])
 def val(o,h):
  a=t.zeros(N,dtype=t.double);a[o[~h]]=z[h.cumsum(0)[~h]];return a
 b=100*(val(od[i],hd[i])-val(of[i],hf[i]));ap=t.stack([(l/r).mean(),(l/s).mean()]);assert abs(b.sum()-100*(ap[1]-ap[0]))<1e-8;X.append(b);aps.append(ap)
X=t.stack(X);D=f.double().log()-d.double().log();out=[]

paths=sorted(map(Path,data.collect_paths(INPUT,names,'sketch')[0]));assert hashlib.sha256('\n'.join(p.relative_to(INPUT).as_posix()for p in paths).encode()).hexdigest()==meta['qsha']
src=[(paths[i].parent.name,paths[i].stem.rsplit('-',1)[0])for i in idx];folds=t.full((len(y),),-1,dtype=t.long)
for j in range(C):
 groups={};sizes=[0,0]
 for i in off[j].tolist():groups.setdefault(src[i],[]).append(i)
 for g in sorted(groups,key=lambda a:(-len(groups[a]),hashlib.sha256(str((42,a)).encode()).digest())):
  h=int(sizes[1]<sizes[0]);folds[groups[g]]=h;sizes[h]+=len(groups[g])
 assert sizes==[20,20],sizes
assert not set(src[i]for i in range(len(y))if not folds[i])&set(src[i]for i in range(len(y))if folds[i])
off=t.stack([t.cat([a[folds[a]==0],a[folds[a]==1]])for a in off]);assert folds.min()==0
logs=[q.double().log() for q in sc]
O=(logs[2]-logs[0]+logs[3]-logs[1])/2
for D in [D,O,D-O]:
 sign=1
 for fold in (0,1):
  train=off[:,fold*20:(fold+1)*20];test=off[:,(1-fold)*20:(2-fold)*20]
  harm=(-(sign*X[train]).mean(1)).relu();change=(sign*D[test]).mean(1);other=sign*X[test].mean(1);row=[]
  for i in range(C):
   assert not harm[i,labs==i].any()
   cells=[]
   for j in range(C):
    if i==j:cells.append(t.zeros(10,dtype=t.double));continue
    mask=labs==j;w=harm[i,mask];h=w.sum();base=w.mean().expand_as(w)
    conf=change[i,mask];own=change[j,mask];rest=(change[:,mask].sum(0)-conf-own)/(C-2)
    cells.append(t.stack([h,(w>0).sum(),w@conf,w@own,w@rest,base@conf,base@own,base@rest,w@other[i,mask],base@other[i,mask]]))
   row.append(t.stack(cells))
  out.append(t.stack(row))
np.savez_compressed('p669.npz',v=t.stack(out).numpy(),official=official,nsrc=len(set(src)),folds=folds.numpy(),names=names,ap=t.stack(aps).numpy(),idx=idx,y=y);print('done')
