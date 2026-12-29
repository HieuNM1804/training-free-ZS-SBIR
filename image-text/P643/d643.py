import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)

C=T.double();C=C-C.mean(0);K=C.T@C;e=t.linalg.eigvalsh(K);print('spec',e[0].item(),e[-1].item());assert e[0]>0
U=t.linalg.solve(K,C.T).T
Q=load('q')[:,0];X=P[:N,0];res=[]
def audit(x,p):
 positive=p>0;z=p.double().log();h=(z-z.mean(1,keepdim=True))@U/90
 return t.stack([(~positive).sum(1).double(),p.min(1).values.double(),(x.double()-h).norm(dim=1),(x.double()-h).abs().amax(1)],1)
for x in X.split(256):res.append(audit(x,post(x)).cpu())
for x in Q:res.append(audit(x[None],post(x)[None]).cpu())
v=t.cat(res).numpy();np.savez_compressed('d643.npz',v=v,e=e.cpu().numpy(),N=N);print('done')
