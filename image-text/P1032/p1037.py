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
E=v&~u;D=u&~v
W=np.zeros((3,C,C));cnt=np.zeros((len(y),4));H=[]
for c in range(C):
 mask=p==c;A=E[:,mask];B=D[:,mask];e=A.sum(1);d=B.sum(1);m=np.minimum(e,d);cnt+=np.stack([e,d,m,m>0],1)
 for i,Z in enumerate((A,B)):
  coeff=m/np.maximum(Z.sum(1),1);T=np.array([(Z[y==j]*coeff[y==j,None]).sum(0)for j in range(C)])
  w=T@T.T;W[i]+=w
  if i==0:W[2]+=np.outer(T.sum(1),T.sum(1))/mask.sum()
  else:assert np.allclose(T.sum(1),np.bincount(y,m))
for x in W:np.fill_diagonal(x,0)
assert np.allclose(cnt[:,0]-cnt[:,1],v.sum(1)-u.sum(1))
np.savez_compressed('p1037.npz',y=y,idx=a['idx'],counts=cnt,W=W,code=sha(__file__),ref=sha('p1034.npz'),elapsed=time.time()-start);print('done')
