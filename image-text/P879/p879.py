import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
a=load('ref').view(83,16,2,4,512)[k::2];J=np.arange(k,83,2);K=len(a);r=a[:,:,:,[2,1,0]].contiguous().view(-1,3,512)
proof=np.load('refinfo.npz');assert len(proof['classes'])==83 and str(proof['refhash'])=='494d45ea7b7d7bb6efb1d6b6389b9fe91ccacfd6b75b0d4580d402fc92b7da15'
H=post(G.flatten(0,1));B=H.view(83,16,-1)[1-k::2].flatten(0,1);aps=[];d=[]
for j,q in enumerate(r):
 u=post(q);s=u@H.T;rank=((1+s.cpu())*.5).topk(1328).indices;hit=(rank//16==int(J[j//32])).float();aps.append(((hit*hit.cumsum(1)/t.arange(1,1329)).sum(1)/16).numpy())
 h=u@B.T;assert h.min()>0;v=h.double().log();z=v[1:]-v[:-1];lin=90*((q[1:]-q[:-1])@T.T);m=((u[:-1]*lin)@B.T)/h[:-1]-(u[:-1]*lin).sum(1,keepdim=True);d.append(t.cat([v,z,z-m.double()],0))
x=t.stack(d).reshape(K,16,2,7,-1,16);x=x-x.mean((-2,-1),keepdim=True);base=x.mean(-1,keepdim=True);out={}
for tag,h in [('all',x),('category',base.expand_as(x)),('within',x-base)]:
 v=h.flatten(-2);diag=v.square().sum(-1).mean((1,2));twin=(v[:,:,0]*v[:,:,1]).sum(-1).mean(1);u=v.mean((1,2));cross=t.einsum('ikd,jkd->ijk',u,u);other=(u.square().sum(-1)*32-diag-twin)/30
 out[tag]=t.stack([diag,twin,other],-1).cpu().numpy();out[tag+'cross']=cross.cpu().numpy()
assert np.max(abs(out['all']-out['within']-out['category']))<1e-6
np.savez_compressed('p879.npz',**out,aps=np.array(aps).reshape(K,32,3),ids=J,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),ref=cache['ref'][0]);print('done')
