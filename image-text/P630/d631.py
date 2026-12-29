import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)

r=R[k::2];g=G[k::2];u=R[1-k::2]
L=(r@T.T).topk(2);a,b=L.indices.unbind(-1);d=T[a]-T[b];m=L.values[...,0]-L.values[...,1];assert (m-(d*r).sum(-1)).abs().max()<1e-5
other=(d*r.flip(2)).sum(-1);photo=(d*g[:,:,None]).sum(-1)
def sd(mate):
 delta=(u[:,:,0]-mate).flatten(0,1);return (d@delta.T).square().mean(-1).sqrt()
s=sd(u[:,:,1]);sham=sd(u[:,:,1].roll(1,1));assert min(s.min(),sham.min())>0
np.savez_compressed('d631.npz',v=t.stack([a.float(),b.float(),m,s,sham,d.norm(dim=-1),other,photo],-1).cpu().numpy(),ids=np.arange(k,83,2));print('done')
