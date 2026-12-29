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
H=post(P);aps=[];rho=[];top=[];checks=[];lab=t.arange(1328)//16
for row,q in zip(ids,V):
 r=[]
 for x in q:
  s=(post(x)@H.T).cpu();ix=((1+s)*.5).topk(1328).indices;hit=(lab[ix]==int(row//16)).float();ap=(hit*hit.cumsum(1)/t.arange(1,1329)).sum(1)/16
  if len(aps)%200==0:
   kd=metrics.evaluate_batch([(v,int(row//16))for v in s],lab,0,100)[:,0];checks.append(float(abs(kd-ap).max()));assert max(checks)<2e-5
  aps.append(ap.numpy());r.append(ix.argsort(1).float())
 rho.append(t.stack(r))
r=t.stack(rho).long();assert r.shape==(len(ids),3,3,1328)
np.savez_compressed('p885.npz',ids=ids,rank=r.numpy().astype('uint16'),ap=np.array(aps).reshape(-1,3,3),checks=checks,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
