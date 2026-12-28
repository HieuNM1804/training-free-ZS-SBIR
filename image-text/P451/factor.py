"""Label-aware diagnostics only. All raw states from P351 and all photos P308."""
import numpy as np, torch as t, json,sys,time
from pathlib import Path
k=int(sys.argv[1]);root=Path('/kaggle/working'); base=root/'residual350a'/str(k);old=root/'wrong308a'/str(k); qdir=root/'recovery351a'/str(k)
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads(Path('encoded.json').read_text());ref=json.loads((old/'encoded.json').read_text())
assert all(m[a]==ref[a] for a in ['model','nq','qsha','beta']) and m['indices']==list(range(m['nq']))
e=np.load(old/'eval.npz');y=e['q'];w=e['w'][y];n=len(y);g=t.from_numpy(e['p']).long();N=len(g);assert N==ref['n'] and n==m['nq']
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
P=t.from_numpy(np.fromfile(old/'posterior_p.bin','<f4').reshape(N,32875)).cuda();assert (P.sum(1)-1).abs().max()<2e-5
from hashlib import sha256
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt')
assert sha256(ck.read_bytes()).hexdigest()==m['model']
matrix=np.fromfile('features.bin','<f4').reshape(n,4,512)
assert np.isfinite(matrix).all() and abs(np.linalg.norm(matrix,axis=2)-1).max()<1e-5
features=t.from_numpy(matrix).cuda();start=time.time();raw=[];ranks=[]
D=root/'geom449a'/str(k);L=json.loads((D/'encoded.json').read_text())['indices'];M=json.loads((base/'done.json').read_text())['indices'];S=np.unique(L+M)
H=[];U=[];R=[];err=[];cut=200 if k else N;G=g.cuda();C=int(g.max())+1
for j,i in enumerate(S):
 l=90*(features[i]@T.T);q=l.softmax(1);d=(q@P.T);v=(l@P.T)[0]
 if j<8:
  p=P[:16].double();p=p/p.sum(1,keepdim=True);a=l[0].double().log_softmax(0);r=(p.log()+a).log_softmax(1);kl=(p*(p.log()-r).nan_to_num()).sum(1);err.append(((p@a.exp()).log()-p@a-kl).abs().max().item())
 kd=((d.cpu()+1)*.5).clamp(t.finfo(t.float32).eps,1.)
 def ap(x):
  rel=(g[x.topk(cut,sorted=True).indices]==int(y[i])).float()
  return ((rel.cumsum(1)/t.arange(1,cut+1)*rel).sum(1)/rel.sum(1).clamp_min(1)).numpy()
 V=t.stack([d[0],v]);H.append([ap(kd)[0],*ap(V.cpu())]);z=(G==int(y[i]));cols=[]
 for h in V:
  u=h[z].sort().values
  auc=1-(t.searchsorted(u,h)+t.searchsorted(u,h,right=True)).float()/(2*len(u));cols.append(t.stack([auc[G==c].mean() for c in range(C)]))
 U.append(t.stack(cols).cpu().numpy());pos=V[:,z];neg=V[:,~z];A1=(pos[0,:,None]-neg[0]).sign_();A2=(pos[1,:,None]-neg[1]).sign_()
 R.append(t.stack([(A2-A1).clamp_min(0).mean()*.5,(A1-A2).clamp_min(0).mean()*.5,(A1+1).mean()*.5,(A2+1).mean()*.5]).cpu().numpy())
 if j%500==0:print(j,time.time()-start,flush=True)
np.savez_compressed('p451.npz',S=S,deep=L,pilot=M,y=y,ap=H,auc=U,flips=R,err=err,qsha=m['qsha'],psha=ref['psha']);print('done',max(err),time.time()-start,flush=True)
