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

Q=load('q');B=post(P[:N,0]);rows=[];checks=[]
split=t.tensor([hashlib.sha256(b'42'+x.tobytes()).digest()[0]%2 for x in P[:N,0].cpu().numpy()]);assert len(split)==N
for g in (0,1):print(g,int((split==g).sum()),t.unique(labs[split==g]).numel(),flush=True)
def grade(s,h):
 n=s.shape[1];o=s.topk(n).indices;u=h[o].double();ap=u*u.cumsum(1)/t.arange(1,n+1);hit=u[:,:200].sum(1);r=ap.sum(1)/h.sum();a=ap[:,:200].sum(1);m=hit.clamp_min(1)
 return t.stack([a/m if k else r,hit/200,a/min(200,int(h.sum())),r],1)
for i,q in enumerate(Q):
 z=post(q[0]);w=z.topk(32).indices;raw=t.cat([(B@z)[None],B[:,w].T]).cpu();kd=(raw+1)*.5;target=labs==int(y[i]);v=[]
 for s in (kd,raw):
  for g in [0,1]:
   m=split==g;v.append(grade(s[:,m],target[m]))
 vals=kd.topk(cut).indices;h=target[vals].float();ap=(h*h.cumsum(1)/t.arange(1,cut+1)).sum(1)/h.sum(1).clamp_min(1);rows.append(t.stack(v));checks.append(ap)
 if i%200==0:print(i,flush=True)
np.savez_compressed('p700.npz',v=t.stack(rows).numpy().astype('f4'),full=t.stack(checks).numpy(),idx=idx,y=y,split=split.numpy());print('done')
