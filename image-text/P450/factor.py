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
K=(T@T.T).mul_(-45.).exp_()
assert t.isfinite(K[:8]).all()
j=t.randperm(len(T),generator=t.Generator().manual_seed(42)).cuda();ji=j.argsort()
checks=[]
def infer(x):
 assert x.shape==(1,512)
 d=90*(x.expand(23,-1).contiguous()@T.T)[0];q=d.softmax(0)
 both=K@t.stack([q,q[ji]],1)
 a=d+both[:,0].log();permuted=d+both[j,1].log()
 expected=d-45*(T@(q@T));temperature=d*(a.std()/d.std())
 ordered=t.empty_like(d).scatter_(0,a.argsort(descending=True),d.sort(descending=True).values)
 null=d+q.sum().log()
 out=t.stack([d,a,expected,permuted,null,temperature,ordered]).softmax(1)
 if len(checks)<4:
  I=t.cat([t.arange(8,device=d.device),a.topk(8).indices]);verify=[]
  for i in I:
   v=x.double()-(T[i].double()+T.double())/2
   verify.append((-90*v.square().sum(1)).logsumexp(0))
  er=t.stack(verify)-a[I].double();checks.append([(er-er.mean()).abs().max().item(),(out[4]-out[0]).abs().max().item()]);assert max(checks[-1])<.0001
 return out
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
for i,x in enumerate(X):
 mat=infer(x[:1]);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat[:2]])@P.T).cpu()[:7]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p450.npz',scores=raw,hit=hit,y=y,checks=checks,idx=m["indices"],psha=m["psha"],qsha=m["qsha"]);print('done',time.time()-start,flush=True)
