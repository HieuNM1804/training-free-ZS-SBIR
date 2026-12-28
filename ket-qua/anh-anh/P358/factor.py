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
 ids=o[32:-1].reshape(-1,2)
 return ids,views[:,ids[:,0]]-views[:,ids[:,1]]
# Labels are only used in this diagnostic, after computing predictors.
idx=P.topk(32,1).indices;count=t.stack([t.bincount(idx[g==c].flatten(),minlength=len(T)) for c in range(len(e['w']))]);glob=count.sum(0);num=t.bincount(g).cuda()[:,None];ref=N*count-num*glob
out=[];start=time.time()
for i,x in enumerate(X):
 ids,diff=inputs(x[:1]);a,b=ids.T;c=int(y[i]);popular=glob[a]-glob[b];gap=ref[:,a]-ref[:,b];local=(count[c,a]+count[c,b])>0
 pred=t.cat([diff.sign(),popular.sign()[None]]).double();real=gap[c];sg=real.sign();assert t.equal(sg[~local],-popular[~local].sign())
 rec=[]
 for keep in [t.ones_like(local),diff[0].abs()<np.log(1.01),t.arange(len(local),device='cuda')>=240]:
  z=keep&(real!=0);a1=z&~local;a2=z&local;eq=z&(popular==0)
  def compute(mask):
   h=real*mask;mass=h.abs().sum();return t.stack([mask.sum().expand(6),.5*(pred@h.sign().double()),pred@h.double(),mass.expand(6)])
  others=t.arange(len(gap),device='cuda')!=c;h=gap[others]*keep
  null=(pred@h.double().T/h.abs().sum(1).clamp_min(1)).mean(1)
  res=t.stack([compute(z),compute(a1),compute(a2),compute(eq)])
  rec.append(t.cat([res.flatten(0,1),null[None]]))
 out.append(t.stack(rec).cpu().numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p358.npz',values=out,y=y);print('done',time.time()-start,flush=True)
