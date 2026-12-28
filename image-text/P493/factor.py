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
 reps=F.normalize(t.stack([u,sel,u+mlp+bias,u+c+bias]),dim=1)
 prob=(90*(t.cat([x[:1],reps,x[1:19]])@T.T)).softmax(1)[:5]
 prob[0]=(90*(x@T.T)).softmax(1)[0]
 checks.append((z-x[0]).abs().max().item());return prob
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
parts=[];dist=[];gap=[];words=[]
for i,x in enumerate(X):
 mat=infer(x,part[i]);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat,mat[:3]])@P.T).cpu()[:5]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 truth=int(y[i]);labs=g[order[:2]];dist.append(t.stack([t.bincount(v[:200],minlength=len(ref['names']))for v in labs]).numpy())
 pos=order[0][labs[0]==truth][0];neg=order[1][labs[1]!=truth][0];diff=P[pos]-P[neg];change=(mat[1]-mat[0])*diff
 ab=(mat[:2]@diff);assert abs((ab[1]-ab[0])-change.sum())<2e-6
 worst=change.argmin();top=ids[:2,0];gap.append([*ab.tolist(),change[worst].item(),*change[top].tolist()]);words.append([labs[0,0],labs[1,0],g[neg],*top.tolist(),worst.item()])
 red=(-change.double()).clamp_min(0);a1=red[diff<0].sum();a2=red[diff>0].sum();assert abs(a1+a2-red.sum())<1e-8
 cs=red.sort(descending=True).values.cumsum(0);count=t.searchsorted(cs,(-ab[1]).double(),right=True)+1
 parts.append([a1.item(),a2.item(),float(ab[1]+a1),float(ab[1]+a2),count.item(),float(red.max()),float(change.double().sum())])
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p493.npz',dist=dist,gap=gap,words=np.array(words,dtype='i4'),scores=raw,parts=parts,hit=hit,y=y,checks=checks,idx=m["indices"],psha=m["psha"],qsha=m["qsha"]);print('done',time.time()-start,flush=True)
