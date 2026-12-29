import torch as t,numpy as np,sys,json,hashlib

from pathlib import Path

from tf_sbir import metrics

t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)

k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N

def load(key):

 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()

P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)

def post(x):return (90*(x@T.T)).softmax(-1)



I=np.arange(k,83,2);Q=load('ref')[:,:2].reshape(83,32,2,512)[I].reshape(-1,512);p=post(Q);g=post(G.flatten(0,1));scores=p@g.T
def eval_score(a):

 order=a.argsort(1,descending=True);J=t.arange(len(Q),device='cuda');src=t.as_tensor(I,device='cuda').repeat_interleave(64)*16+J%64//4;hit=order//16==src[:,None]//16;is_src=order==src[:,None];assert (hit.sum(1)==16).all() and is_src.sum()==len(Q)

 prec=hit.double().cumsum(1)/t.arange(1,1329,device='cuda');ap=(hit*prec).sum(1)/16;peer=((hit&~is_src)*prec).sum(1)/15;own=(prec*is_src).sum(1);assert (ap-(15*peer+own)/16).abs().max()<1e-9

 return t.stack([ap,peer,own],1)

mass,rank=p.sort(dim=1,descending=True,stable=True);mate=t.arange(len(p),device='cuda')^1;swap=t.empty_like(p).scatter_(1,rank,mass[mate]);assert t.equal(swap.sort(1,descending=True).values,mass[mate]);v=t.stack([eval_score(a) for a in (scores,swap@g.T,Q@G.flatten(0,1).T)],1)

assert t.isfinite(v).all()
assert (v[:,0,0]!=v[:,1,0]).sum()>len(p)//4 and (v[:,0,0]!=v[:,2,0]).sum()>len(p)//4
for j,a in enumerate([scores,swap@g.T,Q@G.flatten(0,1).T]):
 for ii in [0,31,len(p)//2,len(p)-1]:
  order=a[ii].cpu().numpy().argsort()[::-1];ranks=np.flatnonzero(order//16==I[ii//64])+1;assert len(ranks)==16
  assert abs((np.arange(1,17)/ranks).mean()-v[ii,j,0].item())<1e-6
np.savez_compressed('p751.npz',ids=I,v=v.cpu().numpy(),pmax=p.max(1).values.cpu().numpy(),negH=(p*p.log()).sum(1).cpu().numpy(),hashes=[cache['ref'][0],cache['p'][0]]);print('done',v.mean(0))

