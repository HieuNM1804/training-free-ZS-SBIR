import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
a=np.load('p881.npz');ids=a['ids'];assert str(a['ref'])==cache['refsha'] and str(a['features'])==hashlib.sha256(Path('third881.bin').read_bytes()).hexdigest()
R=load('ref').reshape(1328,2,4,512)[ids];G=t.from_numpy(np.fromfile('third881.bin','<f4').reshape(-1,4,512)).cuda();assert len(G)==len(R)
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);V=t.cat([R,G[:,None]],1)[:,:,[2,1,0]];P=load('p')[N:,0];assert len(P)==1328
post=lambda a:(90*(a@T.T)).softmax(-1)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('p885.npz')==['3a10679c376312369d2e1e4c2ea72d3e4a1c0dde35209ea601dd37872d412f25','413f3f3e05782411cc72732b3aa18033bcec8388d1f3792441351b77d2763da8'][k]
base=np.load('p885.npz');assert np.array_equal(ids,base['ids'])
rank=base['rank'];H=post(P);H2=H.square();C=H2.sum(1);L=np.arange(1328)//16

Z=np.full((len(ids),3,2,10),np.nan); counts=np.zeros((len(ids),3,3,2),int);diff=[]
nextrow=np.array([np.where(ids//16==j//16)[0][(u+1)%np.sum(ids//16==j//16)] for i,j in enumerate(ids) for u in [np.sum(ids[:i]//16==j//16)]])
assert (ids[nextrow]//16==ids//16).all() and (ids[nextrow]!=ids).all()
def diagnose(i,j,query,swap,s):
 q=query[:,j];s=s[:,j];old=rank[i,:,j];idx=((1+s)*.5).topk(1328).indices.argsort(1).numpy();diff.append(np.sum(idx!=old));b=s.double().log().numpy()
 rr=swap[:,j];pos=np.where((L==ids[i]//16)&(np.arange(1328)!=ids[i]))[0];neg=np.where(L!=ids[i]//16)[0];out=[]
 for h in range(3):
  gap=b[h,neg][None,:]-b[h,pos][:,None];up=neg[np.where(gap>0,gap,np.inf).argmin(1)];dn=neg[np.where(gap<0,-gap,np.inf).argmin(1)]
  a=b[h,up]-b[h,pos];d=b[h,pos]-b[h,dn];ok=(a>0)&(d>0)&(a<=.05)&(d<=.05);keep=pos!=ids[nextrow[i]];counts[i,j,h]=[ok.sum(),(ok&keep).sum()]
  if not ok.any():continue
  y=t.from_numpy(np.stack([pos,up,dn])[:,ok].flatten()).cuda();A=H[y];I=[(h+1)%3,(h+2)%3];W=t.cat([q[h:h+1],q[I],rr[I]])[:,None,:]*A[None,:,:];J=W.sum(2);U=W/J[:,:,None];c=U.square().sum(2);m=(U[1:]*U[0]).sum(2);cos=m/(c[1:]*c[0]).sqrt()
  val=t.stack([J[0].log(),c[0],U[0].amax(1),C[y],m[:2].mean(0),m[2:].mean(0),cos[:2].mean(0),cos[2:].mean(0),J[1:3].log().mean(0),J[3:].log().mean(0)]).view(10,3,-1).cpu().numpy().astype(float)
  gap=val[:,0]-.5*(val[:,1]+val[:,2]);out.append(np.stack([gap.mean(1),gap[:,keep[ok]].mean(1) if keep[ok].any() else np.full(10,np.nan)]))
 if out:
  for e in range(2):
   keepout=[z[e] for z in out if np.isfinite(z[e]).all()]
   if keepout:Z[i,j,e]=np.mean(keepout,axis=0)

for i in range(len(ids)):
 A=[post(x) for x in V[i]];B=[post(x) for x in V[nextrow[i]]];scores=t.stack([(x@H.T).cpu() for x in A]);A=t.stack(A);B=t.stack(B)
 for j in range(3):diagnose(i,j,A,B,scores)
 if i%200==0:print(i,sum(diff))
assert max(diff)==0
np.savez_compressed('p891b.npz',ids=ids,match=ids[nextrow],counts=counts,D=Z,checks=diff,code=sha(__file__),source=sha('p885.npz'));print('done')
