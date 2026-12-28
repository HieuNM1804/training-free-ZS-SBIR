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
diag=[]
for i,x in enumerate(features):
 mat=infer(x);scores=(mat@P.T).cpu()
 if w[i]>=0:
  a=mat[:,int(w[i]),None];ranks.append((1+(mat>a).sum(1)).cpu().numpy())
 else:ranks.append(np.zeros(4,dtype=np.int64))
 kd=((scores+1.)*.5).clamp(t.finfo(t.float32).eps,1.);order=kd.topk(N,sorted=True).indices
 if k:
  top=kd.topk(200,sorted=True).indices;keep=t.ones_like(kd,dtype=t.bool);keep.scatter_(1,top,False)
  order=t.cat([top,order[keep.gather(1,order)].view(len(mat),-1)],1)
 rel=(g[order]==int(y[i])).float();ap=(rel.cumsum(1)/t.arange(1,N+1).float())*rel
 raw.append(t.stack([ap[:,:cut].sum(1)/rel[:,:cut].sum(1).clamp_min(1) for cut in [N,200]]+[rel[:,:200].mean(1)]).numpy())
 ix=t.empty_like(order);ix.scatter_(1,order,t.arange(N).expand_as(order));ix=ix.to(device='cuda',dtype=t.int32)
 gt=(g==int(y[i])).cuda();pos=ix[:,gt];neg=ix[:,~gt];bounds=[]
 for u in pos.split(512,dim=1):
  cmp=neg[:,None,:]<u[:,:,None]
  bounds.append(t.stack([cmp.all(0).sum(-1),cmp.any(0).sum(-1)]));del cmp
 lo,hi=t.cat(bounds,1).sort(1).values.cpu().numpy();I=np.arange(1,len(lo)+1);limit=200 if k else N
 low=int((I+hi<=limit).sum());high=int((I+lo<=limit).sum());truehits=rel[:,:limit].sum(1).numpy();assert low<=truehits.min() and high>=truehits.max()
 prec=np.cumsum(I/(I+lo))/I;upper=prec[max(0,low-1):high].max(initial=0)
 assert upper+1.e-6>=raw[-1][k].max();diag.append([upper,low,high,len(lo),lo[0],lo.sum(),hi.sum(),N])
 if i%1000==0:print(i,time.time()-start,flush=True)
np.savez_compressed('p439.npz',diag=diag,qsha=m['qsha'],scores=raw,ranks=ranks,y=y,w=w,gridsha=sha256(matrix.tobytes()).hexdigest(),psha=ref['psha'],gallery=ref['gallery']);print('done',time.time()-start,flush=True)
