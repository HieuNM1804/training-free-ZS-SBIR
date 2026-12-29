import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N+1328
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])
f=np.load('fresh.npz');path=Path('q720.bin');assert str(f['h'])==hashlib.sha256(path.read_bytes()).hexdigest()
Q2=t.from_numpy(np.memmap(path,mode='c',dtype='<f4').reshape(-1,4,512)).cuda();Q=t.cat([load('q'),Q2]);labels=np.r_[y,f['y']];assert len(Q)==len(labels)
photo=post(P[:N,0]);names=['DD','P376','direct49','directDD','CLS','message','CLS_fixed','textCLS'];a=[];checks=[]
for i,q in enumerate(Q):
 s=post(q[:3])@photo.T
 scores=t.stack([s[0],s[1],P[:N,0]@q[1],P[:N,0]@q[0],P[:N,2]@q[2],P[:N,3]@q[3],P[:N,0]@q[2],s[2]]).cpu()

 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(scores),-1)],1)
 rel=(labs[order]==int(labels[i])).double();r=rel.cumsum(1);num=r[:,-1];ap=r*rel/t.arange(1,N+1,dtype=t.float64)
 inv=((1-rel).cumsum(1)*rel).sum(1)/(num*(N-num));v=t.stack([ap[:,:c].sum(1)/rel[:,:c].sum(1).clamp_min(1)for c in (N,200)]+[rel[:,:200].mean(1),1-inv,rel.argmax(1)+1]);a.append(v[:,[1,2,5]].numpy())
 if i in [0,len(y)-1,len(y),len(Q)-1]:
  e=metrics.evaluate_batch([(row,int(labels[i])) for row in scores],labs,200 if k else 0,200);checks.append(float(abs(e[:,0]-v[k]).max()))
 if i%500==0:print(i,flush=True)
assert max(checks)<.00002 and np.isfinite(a).all();np.savez_compressed('p734.npz',scores=np.array(a,dtype=np.float32),names=np.array(names)[[1,2,5]],y=labels,idx=idx,extra=f['idx'],psha=meta['psha'],gallery=meta['gallery'],qsha=meta['qsha'],checks=checks,model=cache['sha']);print('done')
