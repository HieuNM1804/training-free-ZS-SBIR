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
beta=90;assert m['beta']==beta
Z=T.double();channel_order=t.randperm(512,generator=t.Generator().manual_seed(42)).cuda();checks=[];residuals=[]
def infer(x):
 q=(beta*(x@T.T)).softmax(1)[0];v=x[0].double();D=x[1:].double()-v
 R=(D@v)[:,None]*v;G=D-R;W=t.stack([D,G,R,D[:,channel_order],R-G]);Zx=Z-v
 B=t.eye(22,device=v.device,dtype=t.float64)*22/beta+W@W.mT
 h=W@Zx.T;corr=(h*t.linalg.solve(B,h)).sum(1);dist=Zx.square().sum(1)
 opt=-beta/2*(dist-corr);iso=-beta/2*dist/(1+beta*D.square().sum()/(512*22))
 if len(checks)<3:
  c=t.eye(512,device=v.device,dtype=t.float64)/beta+D.T@D/22
  direct=-.5*(Zx[:128].T*t.linalg.solve(c,Zx[:128].T)).sum(0)
  err=float((direct-opt[0,:128]).abs().max());residuals.append(err);print('check',err,flush=True);assert err<1e-8
 checks.append([float(D.square().sum()),float(R.square().sum()),float(corr[0].std())]);return t.cat([q[None],opt.softmax(1).float(),iso.softmax(0).float()[None]])
oldtokens=np.concatenate([np.load(f)['tokens'] for f in sorted(base.glob('part*.npz'))]);start=time.time();raw=[];hit=[];overlap=[]
for i,x in enumerate(X):
 mat=infer(x);ids=mat.topk(32,1).indices
 assert np.array_equal(np.sort(ids[0].cpu().numpy()),np.sort(oldtokens[i,0]));hit.append((ids==int(w[i])).any(1).cpu().numpy())
 scores=(t.cat([mat,mat,mat,mat[:2]])@P.T).cpu()[:7]
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 if i%250==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p446.npz',scores=raw,hit=hit,y=y,err=max(residuals),gain=np.array(checks),valid=(w>=0));print('done',time.time()-start,flush=True)

