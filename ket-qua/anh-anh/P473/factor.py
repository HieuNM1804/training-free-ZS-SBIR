"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads((base/'done.json').read_text()); ref=json.loads((old/'encoded.json').read_text()); mq=json.loads((qdir/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','names','n','psha','gallery','beta']) and all(m[a]==mq[a] for a in ['nq','model','qsha','indices'])
e=np.load(old/'eval.npz');y=e['q'][m['indices']];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==m['n']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0];X=t.from_numpy(np.fromfile(qdir/'features.bin','<f4').reshape(n,23,512)).cuda()
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
from torch.nn.functional import normalize
md=json.loads(Path('encoded.json').read_text());assert all(md[u]==mq[u] for u in ['model','indices','qsha','nq'])
F=t.tensor(np.fromfile('features.bin','<f4').reshape(n,254,512),device='cuda');assert (X-F[:,:23]).abs().max()<5e-5
J,I=t.tril_indices(22,22,-1,device='cuda');checks=[]
def infer(x,f):
 z=x[0];pair=f[23:];add=normalize(x[I+1]+x[J+1]-z,dim=1)
 def tangent(a):
  return a-(a@z)*z
 u=tangent((pair-add).mean(0))
 a=tangent(add.mean(0));p=tangent(pair.mean(0))
 checks.append([(u-p+a).abs().max().item(),u.norm().item(),(a@u/(a.norm()*u.norm())).item()]);assert checks[-1][0]<1e-5
 def match(b):return b*(u.norm()/b.norm().clamp_min(1e-8))
 features=normalize(t.stack([z,z+u,z-u,z+match(a),z+match(p),z+match(tangent(u.roll(1))),z+match(tangent((x[1:]-z).mean(0)))]),dim=1)
 prob=(90*(features@T.T)).softmax(1);prob[0]=(90*(x@T.T)).softmax(1)[0];return prob
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
for i,x in enumerate(X):
 mat=infer(x,F[i]);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat[:2]])@P.T).cpu()[:7]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p473.npz',scores=raw,hit=hit,y=y,checks=checks,idx=m["indices"],psha=m["psha"],qsha=m["qsha"]);print('done',time.time()-start,flush=True)
