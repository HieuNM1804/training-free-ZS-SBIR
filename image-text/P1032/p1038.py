from pathlib import Path
import numpy as np,torch as t,hashlib,sys,time
from tf_sbir import metrics
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=np.load('p1032.npz');p=np.load('labels.npz')['p'];N=len(p);y=b['y']
assert sha('scores1032.npy')==str(b['scores']);S=np.load('scores1032.npy');assert len(S)==len(y) and S.shape[1]==N
assert sha('patch1032.bin')==str(b['patchhash']);print('verified')
Z=t.from_numpy(np.memmap('patch1032.bin',mode='c',dtype='<f2').reshape(N+len(y),4,49,768)[:,3].copy()).cuda().float()
D=t.cat([((x@x.transpose(1,2)).square().sum((1,2))).sqrt()for x in Z.split(256)]);assert D.min()>0
assert sha('cov1034.npy')==str(np.load('p1034.npz')['saved']);U=np.load('cov1034.npy');scores=[];err=[]
for i in range(len(y)):
 g=Z[:N]@Z[N+i].T;w=g.square().sum((1,2));u=w/(D[:N]*D[N+i]);assert w.min()>0
 err.append(abs(u.cpu().numpy()-U[i]).max());scores.append(((g*g.abs()).sum((1,2))/w).cpu().numpy())
O=np.array(scores);print('err',max(err));assert np.isfinite(O).all() and abs(O).max()<1.0001 and max(err)<1e-5
np.save('orientation.npy',O);out=[]
for i,c in enumerate(y):
 s=S[i];u=U[i];o=O[i];l=np.log(s.astype(float));pos=np.where(p==c)[0];a=((t.from_numpy(s)+1)*.5).topk(200).indices.numpy();z=((t.from_numpy(u)+1)*.5).topk(200).indices.numpy()
 def match(r):
  dl=(l[pos,None]-l[r][None,:])/.05;du=(u[pos,None]-u[r][None,:])/.005;d=np.where((abs(dl)<=1)&(abs(du)<=1),dl*dl+du*du,np.inf);j=d.argmin(0);ok=np.isfinite(d.min(0));v=pos[j[ok]];n=r[ok];w=(1+np.sign(o[v]-o[n]))*.5
  return [[m.sum(),w[m].sum(),(l[v]-l[n])[m].sum(),(u[v]-u[n])[m].sum()]for m in (np.ones(len(n),bool),s[v]<s[n],s[v]>s[n])]
 out.append(match(a[p[a]!=c])+match(z[(p[z]!=c)&~np.isin(z,a)]))
np.savez_compressed('p1038.npz',idx=b['idx'],y=y,out=out,err=err,code=sha(__file__),ref=sha('p1034.npz'),saved=sha('orientation.npy'),elapsed=time.time()-start);print('done')
