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


D=np.zeros((len(ids),3,3,1328));z=np.zeros((len(ids),3,3,3,2));n=np.zeros((len(ids),3,3))
for i in range(len(ids)):
 for h,x in enumerate(V[i]):
  y=(post(x)@H.T).cpu();assert np.array_equal(((1+y)*.5).topk(1328).indices.argsort(1).numpy(),rank[i,h]);D[i,h]=y.double().log().numpy()
for c in np.unique(ids//16):
 a=np.where(ids//16==c)[0];neg=np.where(L!=c)[0];m=len(a);v=D[a];v=v-v[...,neg].mean(-1,keepdims=True);u=(v.sum(1,keepdims=True)-v)/2
 for f,i in enumerate(a):
  pos=np.where((L==c)&(np.arange(1328)!=ids[i]))[0];w=(ids[a,None]!=pos)&(ids[a,None]!=ids[i]);W=w/w.sum(0);control=np.einsum('ab,ahjf->bhjf',W,u);delta=u[f]-control
  A=delta[np.arange(15),:,:,pos].transpose(1,2,0);B=delta[...,neg].transpose(1,2,0,3);z[i,:,:,0]=A.mean(-1);z[i,:,:,1]=B.mean((-1,-2))
  r=rank[i].astype(float)+1;P1=r[...,pos,None];loss=(r[...,None,neg]<P1)/P1/16;n[i]=loss.sum((-1,-2));src=r[...,ids[i]];own=((r[...,neg]<src[...,None]).sum(-1)/src)/16;assert abs(1-n[i]-own-base['ap'][i]).max()<2e-6
  raw=u[f];K=raw[...,pos,None]-raw[...,None,neg];G=A[...,None]-B
  for j,g in enumerate([K,G]):
   z[i,:,:,:,j]=np.einsum('hbpq,hjpq->hbj',loss,g)
 print(c) if c%20<2 else None
np.savez_compressed('p893.npz',ids=ids,parts=z,weights=n,code=sha(__file__),parent=sha('p885.npz'));print('done')
