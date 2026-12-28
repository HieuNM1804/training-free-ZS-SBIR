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
new=root/'parts484a'/str(k);meta=json.loads((new/'encoded.json').read_text());assert all(meta[a]==ref[a] for a in ['qsha','model','nq','beta'])
part=t.from_numpy(np.fromfile(new/'features.bin','<f4').reshape(-1,6,512)[m['indices']]).cuda();checks=[]
def infer(x,bank):
 z,c,mean,sel,mlp,bias=bank
 u=mean+sel;F=t.nn.functional
 assert (z-x[0]).abs().max()<.0001
 V=t.stack([u+(0 if j&1 else c)+(0 if j&2 else mlp)+(0 if j&4 else bias)for j in range(8)])
 assert (F.normalize(V[:1],dim=1)[0]-z).abs().max()<.0001
 ctrl=F.normalize(t.stack([u,sel,u+mlp+bias,u+c+bias]),dim=1)
 ratio.append((V[0].norm()/V[7].norm()).item())
 reps=t.cat([V/V[0].norm(),V/V[7].norm(),ctrl[2:]]);reps[15]=ctrl[0]
 prob=(90*(t.cat([reps,x[1:6]])@T.T)).softmax(1)[:18]
 prob[0]=(90*(x@T.T)).softmax(1)[0]
 a,b=prob[0],prob[17];av,ai=a.sort(descending=True,stable=True);bv,bi=b.sort(descending=True,stable=True)
 # Order B on A spectrum and order A on B spectrum. Partition swaps at rank 1 as well.
 def swap(q,ix,vals):return t.zeros_like(q).scatter(0,ix,vals)
 def shape(z,v):return t.cat([v[:1],z[1:]*((1-v[:1].double()).clamp_min(0)/z[1:].double().sum()).float()])
 mat=t.stack([a,swap(a,bi,av),swap(b,ai,bv),b,swap(a,ai,shape(av,bv)),swap(b,bi,shape(bv,av)),swap(a,ai,shape(bv,av)),swap(b,bi,shape(av,bv))])
 assert (mat.sum(1)-1).abs().max()<.00001
 rid.append([int(ai[0]),int(bi[0]),float(av[0]),float(bv[0]),float(av[:32].sum()),float(bv[:32].sum())]);return mat
rid=[]
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
gaps=[];ratio=[]
for i,x in enumerate(X):
 mat=infer(x,part[i]);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat[:7]])@P.T).cpu()[:8]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 truth=int(y[i]);labs=g[order[0]];pos=order[0][labs==truth][0];neg=order[0][labs!=truth][0];gaps.append((mat@(P[pos]-P[neg])).cpu().numpy())
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p496.npz',scores=raw,hit=hit,y=y,gaps=gaps,rid=rid,ratios=ratio,idx=m['indices'],psha=m['psha'],qsha=m['qsha']);print('done',time.time()-start,flush=True)