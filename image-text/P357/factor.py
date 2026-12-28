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
# Single-query predictors computed without photo or label input.
center=T-T.mean(0);dist=center.norm(dim=1);unit=lambda a:a/a.norm().clamp_min(1e-12)
perm=t.randperm(len(T),generator=t.Generator().manual_seed(42)).cuda()
def inputs(x):
 dd=90*(x.expand(23,-1).contiguous()@T.T)[0];o=dd.argsort(descending=True,stable=True);p=dd.softmax(0)
 H=center[o[:32]];U=t.linalg.qr(H.T,mode='reduced').Q
 a=U@(U.T@x[0]);b=unit(H.mean(0));b=b*(b@x[0]);z=90*(center@a);avg=90*(center@b)
 assert (H@(x[0]-a)).abs().max()<2e-6
 views=t.stack([dd,z,avg,dist,z[perm]])
 # Adjacent swaps only in non-overlapping pairs (33,34) to (32873,32874).
 ids=o[32:-1].reshape(-1,2);diff=views[:,ids[:,0]]-views[:,ids[:,1]]
 pair=p.expand(5,-1).clone();pair[:,ids.flatten()]=t.where((diff<0)[:,:,None],p[ids.flip(1)],p[ids]).flatten(1)
 z0=90*(center@x[0]);variants=t.stack([z,2*z-z0,z0-z,avg,z[perm]])
 # Locked head preserves order, mass of tail and DD identities in its top 32.
 locked=p.expand(5,-1).clone();tail=o[32:];idx=variants[:,tail].argsort(dim=1,descending=True,stable=True)
 locked.scatter_(1,tail[idx],p[tail].expand(5,-1));assert t.allclose(locked[:,o[:32]],p[o[:32]])
 mat=t.cat([pair,locked,variants.softmax(1)])
 assert (mat.sum(1)-1).abs().max()<2e-5
 return mat,ids,diff
# Post-hoc targets are created only outside inputs().
idx=P.topk(32,1).indices;glob=t.bincount(idx.flatten(),minlength=len(T));targets=[]
for c in range(len(e['w'])):
 pos=(g==c);cnt=t.bincount(idx[pos].flatten(),minlength=len(T));num=int(pos.sum())
 targets.append((cnt*N-glob*num).double()/(num*(N-num)))
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);stat=[];raw=[];hit=[];start=time.time()
for i,x in enumerate(X):
 mat,ids,diff=inputs(x[:1]); words=mat.topk(32,dim=1).indices
 assert np.array_equal(np.sort(oldtokens[i,0]),np.sort(words[0].cpu().numpy()))
 hit.append((words==int(w[i])).any(1).cpu().numpy())
 ref=targets[int(y[i])];gap=ref[ids[:,0]]-ref[ids[:,1]];orientation=diff.sign()*gap.sign()
 groups=[t.ones_like(gap,dtype=t.bool),diff[0].abs()<np.log(1.01),t.arange(len(gap),device='cuda')>=240]
 parts=[]
 for mask in groups:
  keep=mask&(gap!=0);a=(orientation[:,keep].mean(1)+1)*.5
  b=(diff.sign()[:,keep]*gap[keep]).sum(1)/gap[keep].abs().sum().clamp_min(1e-25)
  parts.append(t.stack((a,b)).cpu().numpy())
 stat.append(parts)
 # Same GEMM shape as P350 for replay of DD.
 pads=t.cat([mat,mat[:8]]); scores=(pads@P.T).cpu()[:len(mat)]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);cut=200 if k else N
 rel=(g[kd.topk(cut,sorted=True).indices]==int(y[i])).float()
 ap=((rel.cumsum(1)/t.arange(1,cut+1).float())*rel).sum(1)/rel.sum(1).clamp_min(1)
 raw.append(ap.numpy())
 if i%200==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p357.npz',ap=raw,st=stat,hit=hit,y=y,w=w);print('done',time.time()-start,flush=True)
