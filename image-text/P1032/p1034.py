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
P=t.from_numpy(p).long();rows=[];M=[];QQ=[];A=[]
def kernel(q,photo,den):
 return (photo@q.T).square().sum((1,2))/den
for i,(s,c) in enumerate(zip(S,y)):
 q=Z[N+i];U=kernel(q,Z[:N],D[:N]*D[N+i]);assert U.min()>=0 and U.max()<1.0002
 T=U.cpu();u=T.numpy();QQ.append(u)
 A.append(metrics.evaluate_batch([(T,int(c))],P,200 if k else 0,200 if k else 100)[0].numpy())
 l=np.log(s.astype(float));kd=(s+1)*.5;a=np.argsort(-kd,kind='stable');pos=a[p[a]==c];neg=a[p[a]!=c];top=a[:200];top=top[p[top]!=c];v=pos[np.argsort(l[pos])];target=l[top,None]+np.array([-1,1])*np.log(2)
 j=np.searchsorted(l[v],target);can=v[np.stack([j-1,j],-1).clip(0,len(v)-1)];w=np.abs(l[can]-target[...,None]);m=np.take_along_axis(can,w.argmin(-1)[...,None],-1)[...,0]
 ok=(w.min(-1)<=.05).all(1)&(kd[m[:,0]]<kd[top])&(kd[m[:,1]]>kd[top]);r=top[ok];m=m[ok];good=(np.sign(u[m]-u[r,None])+1)*.5
 rows.append([len(r),*good.sum(0),int(p[a[0]]==c),np.sign(u[pos[0]]-u[neg[0]]),int(p[u.argmax()]==c),len(top)])
 if i%200==0:print(i,time.time()-start)
np.save('cov1034.npy',np.array(QQ));np.savez_compressed('p1034.npz',idx=b['idx'],y=y,rows=rows,ap=A,code=sha(__file__),ref=sha('p1032.npz'),saved=sha('cov1034.npy'),elapsed=time.time()-start);print('done')
