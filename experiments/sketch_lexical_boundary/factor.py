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
# Frozen bank. Compute the worst normalized violation in the entire vocabulary.
V=len(T);B=t.empty((V,V),device=T.device);t.manual_seed(42)
for j in range(0,V,1024):
 a=T[j:j+1024];r=t.cdist(a,T,compute_mode='use_mm_for_euclid_dist');r[r<1e-3]=t.inf;B[j:j+1024]=1/r
B.fill_diagonal_(0);checks=float(abs(T.norm(dim=1)-1).max());assert checks<1e-5
print('bank',checks,B.max().item(),flush=True)
@t.no_grad()
def infer(x):
 L=(90*(x@T.T))[0];winner=L.argmax();Z=t.empty_like(L)
 for j in range(0,V,4096):
  y=L[j:j+4096];Z[j:j+4096]=((y[:,None]-L)*B[j:j+4096]).amin(1)
 assert Z[winner]==0 and Z.max()==0
 assign=lambda a,b:t.empty_like(a).scatter_(0,a.argsort(descending=True,stable=True),b.sort(descending=True).values)
 logits=t.stack([L,Z,(L-L.max())*B[winner],assign(Z,L),assign(L,Z)])
 return logits.softmax(1)
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
gaps=[];ratio=[]
for i,x in enumerate(X):
 mat=infer(x);ratio.append(mat.max(1).values.cpu().numpy());ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat,mat[:3]])@P.T).cpu()[:5]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 truth=int(y[i]);labs=g[order[0]];pos=order[0][labs==truth][0];neg=order[0][labs!=truth][0];gaps.append((mat@(P[pos]-P[neg])).cpu().numpy())
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p512.npz',scores=raw,hit=hit,y=y,gaps=gaps,ratios=ratio,checks=checks,idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',time.time()-start,flush=True)