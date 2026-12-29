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
R=np.random.default_rng(42);rows=[];start=time.time()
z=np.load('assess609v.npz');ap=z['rows'][:,0,0].astype(float);assert np.array_equal(src,z['src']) and np.array_equal(y,z['y'])
for i,x in enumerate(S):
 sib=siblings[src[i]];sib=sib[sib!=i];pool=np.where((y==y[i])&(src!=src[i]))[0];out=[]
 if len(sib):
  o=t.from_numpy(x).topk(len(x)).indices.numpy();hit=labels[o]==y[i];r=hit.nonzero()[0];pos=o[r];neg=o[~hit]
  cnt=np.searchsorted(-x[neg],-x[pos]);weight=(pos!=src[i])*cnt/(r+1)/len(r);mass=weight.sum()
  assert abs(mass-z['rows'][i,0,2])<1.e-6
  if mass>0:
   h=R.choice(len(pos),256,p=weight/mass);a=pos[h];b=neg[R.integers(cnt[h])]
   for j in sib:
    t0=pool[np.argsort(abs(ap[pool]-ap[j]),kind='stable')];first=np.unique(src[t0],return_index=True)[1];u=t0[np.sort(first)[:4]]
    if len(u)!=4 or max(abs(ap[u]-ap[j]))>.01:continue
    idx=np.where(a[None]==src[u[:3],None],u[3],u[:3,None]);assert (src[idx]!=a).all()
    out.append([(S[j,a]>S[j,b]).mean(),(S[idx,a]>S[idx,b]).mean(),abs(ap[j]-ap[idx]).mean(),ap[j]-ap[idx].mean()])
 rows.append([len(out),len(sib),*(np.mean(out,axis=0) if out else [0.]*4)])
 if i%2000==0:print(i,time.time()-start,flush=True)
np.savez_compressed('ap611.npz',data=np.array(rows,dtype='f4'),y=y);print('done')
