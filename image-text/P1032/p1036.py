from pathlib import Path
import numpy as np,torch as t,sys,time,hashlib
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=np.load('p1032.npz');b=np.load('p1034.npz');y=a['y'];p=np.load('labels.npz')['p'];N=len(p);C=p.max()+1
assert sha('scores1032.npy')==str(a['scores']) and sha('cov1034.npy')==str(b['saved'])
def fp(path):
 m=np.zeros((len(y),N),bool)
 for i,s in enumerate(np.load(path)):
  idx=((t.from_numpy(s)+1)*.5).topk(200).indices.numpy();m[i,idx]=p[idx]!=y[i]
 return m
u=fp('scores1032.npy');v=fp('cov1034.npy');ncls=np.bincount(p);res=[]
for z in (u,v,v&~u,u&~v):
 count=np.array([z[y==c].sum(0)for c in range(C)]);rest=count.sum(0)-count
 expected=np.array([np.bincount(p,w)/ncls for w in rest]);assert rest.min()>=0
 out=[]
 for c,r in zip(y,z):
  hit=rest[c,r];null=expected[c,p[r]];out.append([r.sum(),hit.sum(),null.sum(),(hit>0).sum(),(hit-null).sum()])
 res.append(out)
np.savez_compressed('p1036.npz',y=y,idx=a['idx'],res=np.array(res),code=sha(__file__),ref=sha('p1034.npz'),elapsed=time.time()-start);print('done')
