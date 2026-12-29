import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)

I=np.arange(k,83,2);D=post(G.flatten(0,1)).double();V=post(R[k::2].reshape(-1,512)).double();X=V.reshape(len(I),16,2,-1);Y=X.flip(2)
raw=V@D.T;assert raw.min()>0
L=t.arange(1328,device='cuda');src=t.as_tensor(I,device='cuda').repeat_interleave(32)*16+t.arange(32,device='cuda').repeat(len(I))//2
alt=src//16*16+(src+1)%16;truth=src[:,None]//16==L//16
rows=[];errors=[]
for mate in [Y,Y.roll(-1,1)]:
 u=mate.reshape_as(V);ind=(raw*(u@D.T)).sqrt();same=(V.sqrt()*u.sqrt())@D.T;assert (same/ind).max()<1+1.e-7
 check=(V[:8,None]*D[None,:9]);other=(u[:8,None]*D[None,:9]);bc=((check/check.sum(2,True)).sqrt()*(other/other.sum(2,True)).sqrt()).sum(2);errors.append((bc-same[:8,:9]/ind[:8,:9]).abs().max().item())
 for score in [raw,ind,same]:
  order=score.argsort(1,descending=True);out=[]
  for h in range(3):
   o=order if h==0 else order[(order!=src[:,None])&((order!=alt[:,None])|(h==1))].reshape(len(src),-1)
   hit=truth.gather(1,o);c=hit.double().cumsum(1);m=16-h;assert (c[:,-1]==m).all();r=L[:o.shape[1]].double()+1
   ap=(hit*c/r).sum(1)/m;cost=c*(c+1)/(2*m*r*(r+1));cost[:,-1]+=(m+1)/(2*(1+len(r)))
   assert (ap-cost.sum(1)).abs().max()<1e-10
   out.append(t.stack([ap,c.sum(1),c[:,15],c[:,199],cost[:,:16].sum(1),cost[:,16:200].sum(1),cost[:,200:].sum(1)],1))
  rows.append(t.stack(out,1))
assert max(errors)<1e-8
np.savez_compressed('p690.npz',v=t.stack(rows).cpu().numpy(),ids=I,e=errors);print('done')
