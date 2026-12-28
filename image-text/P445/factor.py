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
for j,i in enumerate(sel):
 q=infer(features[i])[0].double();gt=P[gpu_g==int(y[i])].double();best=(gt@q).max()
 ix=t.from_numpy(ids[ptr[i]:ptr[i+1]].astype('int64')).cuda()
 c=(P[ix].double()*q).cumsum(0)/t.arange(1,len(ix)+1,device=P.device)[:,None].double()
 margin=c.sum(1,keepdim=True)-c.topk(8).values.cumsum(1)-best
 bestgap,arg=margin.max(0);out.append(t.stack([margin[0],bestgap]).cpu().numpy());witness.append((arg+1).cpu().numpy());M.append(best.item())
 if j%500==0:print(j,time.time()-start,flush=True)
np.savez_compressed('p445.npz',delta=out,witness=witness,M=M,sel=sel,y=y,qsha=m['qsha'],psha=ref['psha'],gallery=ref['gallery'],gridsha=sha256(matrix.tobytes()).hexdigest());print('done',time.time()-start,flush=True)
