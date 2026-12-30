from pathlib import Path
import numpy as np,torch as t,hashlib,sys,time
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=np.load('p1032.npz');lab=np.load('labels.npz');p=lab['p'];N=len(p);y=b['y'];assert np.array_equal(y,lab['q'])
assert sha('scores1032.npy')==str(b['scores']);S=np.load('scores1032.npy');assert len(S)==len(y) and S.shape[1]==N
assert sha('patch1032.bin')==str(b['patchhash']);print('verified',flush=True)
Z=t.from_numpy(np.memmap('patch1032.bin',mode='c',dtype='<f2').reshape(N+len(y),4,49,768)).cuda()
ix=t.arange(49,device='cuda');xy=t.stack([ix//7,ix%7],1);A=((xy[:,None]-xy[None,:]).abs().sum(-1)==1).float();assert A.sum()==168
C=A-(1-t.eye(49,device='cuda'))/14
def kernels(q,v):
 g=q@v.transpose(-1,-2)
 return t.stack(((g.square()).sum((-1,-2)),((C@g@C)*g).sum((-1,-2))),-1)
selfK=t.cat([kernels(x.float(),x.float())for x in Z.split(128)]);assert selfK.min()>0
R=[];M=[];M0=[]
for i,(s,c)in enumerate(zip(S,y)):
 l=np.log(s.astype(float));kd=(s+1)*.5;a=np.argsort(-kd,kind='stable');pos=a[p[a]==c];neg=np.where(p!=c)[0];neg=neg[np.argsort(l[neg])];target=l[pos,None]+np.array([1,-1])*np.log(2)
 j=np.searchsorted(l[neg],target);can=neg[np.stack([j-1,j],-1).clip(0,len(neg)-1)];w=np.abs(l[can]-target[...,None]);m=np.take_along_axis(can,w.argmin(-1)[...,None],-1)[...,0]
 ok=(w.min(-1)<=.05).all(1)&(kd[m[:,0]]>kd[pos])&(kd[m[:,1]]<kd[pos]);r=np.flatnonzero(ok);rank=np.empty(N,int);rank[a]=np.arange(1,N+1)
 if len(r):
  z=r[np.linspace(0,len(r)-1,min(16,len(r))).round().astype(int)];
  for u in z:R.append([i,pos[u],*m[u],rank[pos[u]]]);M.append(l[m[u]]-l[pos[u]])
 M0.append(len(r))
R=np.asarray(R);M=np.asarray(M);print('tuples',len(R));W=[];G=[]
for chunk in t.tensor(R,device='cuda').split(64):
 q=chunk[:,0]+N;v=chunk[:,1:4];K=kernels(Z[q,None].float(),Z[v].float())/(selfK[q,None]*selfK[v]).sqrt();assert K.isfinite().all() and K.abs().max()<1.0002
 G.append(K.cpu().numpy());W.append((K[:,0:1]-K[:,1:]).sign().to(t.int8).cpu().numpy())
W=np.concatenate(W);G=np.concatenate(G);assert np.abs(np.abs(M)-np.log(2)).max()<=.05
np.savez('raw1033.npz',R=R,M=M,G=G)
def byq(x):
 out=np.zeros((len(y),*x.shape[1:]),dtype='f8');np.add.at(out,R[:,0],x);return out
sub=R[:,4]<=(200 if k else N)
np.savez_compressed('p1033.npz',idx=b['idx'],y=y,eligible=M0,n=byq(np.ones(len(W))).astype('i2'),inside=byq(sub).astype('i2'),signed=byq(W).astype('i2'),signcut=byq(W*sub[:,None,None,None]).astype('i2'),margins=byq(M).astype('f4'),raw=sha('raw1033.npz'),ref=sha('p1032.npz'),code=sha(__file__),elapsed=time.time()-start);print('done')
