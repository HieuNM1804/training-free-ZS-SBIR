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
for h in [0,1]:
 p=post(P[:,h]);sc.append(t.stack([p@post(q[0]) for q in Q]).cpu());del p
d,f=sc;assert min(d.min(),f.min())>0
Y=t.from_numpy(y);C=len(names);off=t.stack([t.where(Y==j)[0] for j in range(C)]);assert off.shape==(C,40)
def ranks(x):
 o=((x+1)*.5).topk(200).indices;hit=labs[o]==Y[:,None];return o,hit
od,hd=ranks(d);of,hf=ranks(f);X=[];aps=[]
for i in range(len(y)):
 r=t.where(hd[i])[0]+1;s=t.where(hf[i])[0]+1;m=min(len(r),len(s));l=t.arange(1,m+1).double();w=l/(r[:m]*s[:m])/max(1,len(r),len(s));z=t.cat([w.flip(0).cumsum(0).flip(0),w.new_zeros(1)])
 def val(o,h):
  a=t.zeros(N,dtype=t.double);a[o[~h]]=z[h.cumsum(0)[~h].clamp_max(m)];return a
 b=100*(val(od[i],hd[i])-val(of[i],hf[i]));ap=t.stack([(t.arange(1,len(o)+1).double()/o).sum()/max(1,len(o)) for o in [r,s]]+[b.sum()/100]);assert abs(b.sum()-100*(l/s[:m]-l/r[:m]).sum()/max(1,len(r),len(s)))<1e-8;X.append(b);aps.append(ap)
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

for sign in [1,-1]:
 base=(d if sign==1 else f).double().log()
 for fold in (0,1):
  train=off[:,fold*20:(fold+1)*20];test=off[:,(1-fold)*20:(2-fold)*20]
  harm=(-sign*X[train].mean(1)).relu();R=t.stack([base[train].mean(1),base[test].mean(1),sign*D[test].mean(1)])
  total=R.sum(1);row=np.zeros((2,C,C,6))
  for i in range(C):
   for j in range(C):
    if i==j:continue
    H=harm[i,labs==j];w=H[H>0];row[:,i,j,0]=w.sum()
    if not len(w):continue
    S=(R[:,i]-(total-R[:,i]-R[:,j])/(C-2))[:,labs==j];M=S[:,H>0];B=S[:,H==0]
    for a in range(2):
     if B.size(1)<2:continue
     z,ids=B[a].sort();u=M[a];o=t.searchsorted(z,u).clamp(1,len(z)-1);l=z[o-1];h=z[o];ok=(l<u)&(u<h)&(t.maximum(h-u,u-l)<=.1)
     if not ok.any():continue
     delta=M[:,ok]-t.lerp(B[:,ids[o[ok]-1]],B[:,ids[o[ok]]],((u[ok]-l[ok])/(h[ok]-l[ok]))[None])
     assert delta[a].abs().max()<1e-10
     row[a,i,j,1:]=[w[ok].sum(),ok.sum(),*(delta@w[ok]).tolist()]
  out.append(row)
np.savez_compressed('p672.npz',v=out,folds=folds.numpy(),names=names,ap=t.stack(aps).numpy(),idx=idx,y=y);print('done')
