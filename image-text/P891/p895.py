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


z=np.zeros((len(ids),3,3,2,2,2,2));n=np.zeros((len(ids),3,3));assert rank.shape==(len(ids),3,3,1328)
for c in np.unique(ids//16):
 a=np.where(ids//16==c)[0];neg=np.where(L!=c)[0];allpos=np.where(L==c)[0];r=rank[a].astype(float)+1
 u=r[...,allpos,None];good=u<r[...,None,neg]
 loss=(~good)/u/16;assert np.max(abs(1-loss.sum((-1,-2))-base['ap'][a]))<2e-6
 for j,o in enumerate([0,2]):
  for w in (0,1):
   for v in (0,1):
    B=((good[:,:,o]==w)&(good[:,:,1]==v)).astype(float);m=(B.sum(1,keepdims=True)-B)/2;donor=ids[a,None]!=allpos;total=(m*donor[:,None,:,None]).sum(0)
    for f,i in enumerate(a):
     P=donor[f];control=(total-m[f]*P[:,None])/(donor.sum(0)-P)[:,None];W=loss[f]*P[:,None];n[i]=W.sum((-1,-2));z[i,:,:,j,:,w,v]=np.einsum('hjpq,bhpq->hjb',W,np.stack([m[f],control]))
 if c%20<2:print(c)
assert abs(z.sum((-1,-2))-n[:,:,:,None,None]).max()<1e-8
np.savez_compressed('p895.npz',ids=ids,parts=z.mean(1),weights=n,code=sha(__file__),parent=sha('p885.npz'));print('done')
