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
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
D=root/'full376a'/str(k);meta=json.loads((D/'encoded.json').read_text());assert all(meta[a]==ref[a] for a in ['model','qsha','nq','beta'])
F=t.from_numpy(np.fromfile(D/'features.bin','<f4').reshape(-1,4,512)[m['indices']]).cuda()
err=(F[:,0]-X[:,0]).abs().max().item();print('err',err,flush=True);assert err<1e-4
def score(x):return (((90*(x@T.T)).softmax(1)@P.T).cpu()+1.)*.5
raw=[];pairs=[];start=time.time()
for i,x in enumerate(X):
 d=score(F[i]);v=score(x);top=d[0].topk(200).indices
 kd=t.cat([d,v]);cut=200 if k else N;ids=kd.topk(cut).indices
 rel=(g[ids]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,cut+1).float())*rel
 raw.append((ap.sum(1)/rel.sum(1).clamp_min(1)).numpy())
 good=g[top]==int(y[i]);u=top[good];r=top[~good]
 h=kd[:,u,None]-kd[:,None,r];a=h[4:];stats=[]
 for b in [h[:4],h[:1]]:
  wrong=(b<0).all(0);right=(b>0).all(0)
  stats.append(t.stack([(w&z).sum((1,2)) for w in [wrong,right] for z in [a>0,a<0,a==0]],-1))
 pairs.append(t.stack(stats).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p440.npz',ap=raw,pairs=np.asarray(pairs,dtype=np.uint16),y=y,err=err);print('done',flush=True)
