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
def infer(x):
 assert x.shape==(4,512)
 return (90*(x@T.T)).softmax(1)
Z=np.load('p442.npz');assert np.array_equal(y,Z['y']) and np.array_equal(g.numpy(),Z['g']);ptr=Z['ptr'];ids=Z['ids'];assert P.min()>=0
sel=np.flatnonzero(np.diff(ptr)>0);out=[];witness=[];M=[];gpu_g=g.cuda()
P=P.double();errors=[];checks=[];mass=[]
for j,i in enumerate(sel):
 q=infer(features[i])[0].double();top=q.topk(32).indices;d=q.max();ok=gpu_g==int(y[i]);base_score=P@q
 index=t.cat([top,t.tensor([max(0,int(w[i]))],device=q.device)])
 score=base_score[:,None]+d*P[:,index];delta=score[ok].amax(0)-score[~ok].amax(0)
 if j<2:
  a=q.clone();a[top[0]]+=d;errors.append(float((P@a-score[:,0]).abs().max()))
 if w[i]<0:delta[-1]=t.nan
 out.append(delta.cpu().numpy());witness.append(top.cpu().numpy());M.append(base_score[ok].max().item());checks.append((base_score[ok].max()-base_score[~ok].max()).item());mass.append(d.item())
 if j%500==0:print(j,time.time()-start,flush=True)
np.savez_compressed('p447.npz',delta=out,h=witness,M=M,sel=sel,y=y,w=w,mass=mass,dd=checks,err=max(errors),qsha=m['qsha'],psha=ref['psha'],gallery=ref['gallery'],gridsha=sha256(matrix.tobytes()).hexdigest());print('done',time.time()-start,flush=True)
