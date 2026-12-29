import sys,numpy as np,torch as t,hashlib,json,time
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path.cwd().parent));t.set_num_threads(1);k=int(sys.argv[1]);meta=json.loads(Path('encoded.json').read_text());g=np.load('eval.npz');labels=t.from_numpy(g['p']).long();y=t.from_numpy(g['q']).long()
from experiments.one_sketch.evaluate import data,INPUT
names=meta['names']; assert sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)])==names
paths=[]
for typ,key in [('photo','psha'),('sketch','qsha')]:
 files=sorted(map(Path,data.collect_paths(INPUT,names,typ)[0]));paths.append(files)
 assert hashlib.sha256('\n'.join(p.relative_to(INPUT).as_posix() for p in files).encode()).hexdigest()==meta[key]
ps,qs=paths
ix=defaultdict(list)
for i,p in enumerate(ps):ix[(p.parent.name,p.stem)].append(i)
def source(p):
 a=ix.get((p.parent.name,p.stem.rsplit('-',1)[0]),[])
 return a[0] if len(a)==1 else -1
src=t.tensor(list(map(source,qs)))
print('matches',int((src>=0).sum()),len(src));assert (labels[src[src>=0]]==y[src>=0]).all()

S=np.memmap('score609.bin',dtype='f4',mode='c',shape=(len(y),len(labels)));src=src.numpy();y=y.numpy();labels=labels.numpy();assert min(src)>=0
siblings={j:np.where(src==j)[0] for j in np.unique(src)}
peers={l:np.unique(src[y==l])for l in np.unique(y)}
R=[np.random.default_rng(s) for s in [42,2026]];rows=[];start=time.time()
for i,x in enumerate(S):
 sib=siblings[src[i]];sib=sib[sib!=i];pool=peers[y[i]];pool=pool[pool!=src[i]];res=[]
 for cut in (len(x),200):
  o=t.from_numpy(x).topk(cut).indices.numpy();hit=labels[o]==y[i];r=hit.nonzero()[0];pos=o[r];neg=o[~hit];m=len(r)
  ap=((np.arange(m)+1)/(r+1)).sum()/max(m,1)
  cnt=np.searchsorted(-x[neg],-x[pos]);weight=(pos!=src[i])*cnt/(r+1)/max(1,m);mass=weight.sum();v=[ap,m,mass]
  for rng in R:
   if not len(sib) or not mass:v.extend([0,0]);continue
   h=rng.choice(m,256,p=weight/mass);a=pos[h];b=neg[rng.integers(cnt[h])];assert np.all(x[a]<x[b]);u=rng.choice(pool,15,replace=False)
   pick=np.array([rng.choice(siblings[j])for j in u]);idx=np.where(a[None]==u[:14,None],pick[-1],pick[:14,None]);assert (src[idx]!=a).all()
   v.extend([(S[sib[:,None],a]>S[sib[:,None],b]).mean(),(S[idx,a]>S[idx,b]).mean()])
  res.append(v)
 rows.append(res)
 if i%2000==0:print(i,time.time()-start,flush=True)
np.savez_compressed('assess609v.npz',y=y,src=src,rows=np.array(rows,dtype='f4'));print('done')
