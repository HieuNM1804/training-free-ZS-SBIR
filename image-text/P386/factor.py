from pathlib import Path
import sys,json,time,torch as t,numpy as np
k=int(sys.argv[1]);root=Path('/kaggle/working');t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
m=json.loads(Path('encoded.json').read_text());base=root/'residual350a'/str(k);ref=json.loads((base/'done.json').read_text());assert all(m[a]==ref[a]for a in ['nq','indices','model','qsha'])
T=t.load(base.parent/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0]
X=t.from_numpy(np.fromfile('features.bin','<f4').reshape(m['nq'],67,512)).cuda();rng=np.random.default_rng(42)
shuffle=t.tensor(np.stack([2*rng.permutation(11)+j for j in [0,1]],1).ravel(),device='cuda');print(shuffle.tolist(),flush=True)
def score(x):
 assert x.shape==(67,512)
 L=90*(x@T.T);idx=L[0].topk(32).indices
 delta=L[0]-L[1:];z=(delta[:,idx]/delta.std(1,keepdim=True).clamp_min(1e-12)).reshape(22,3,16,2)
 c,p,_=(z[...,0]-z[...,1]).unbind(1)
 common=lambda a,b:((a.sign()+b.sign())*.5*t.minimum(a.abs(),b.abs())).mean(0)
 s=t.stack([common(c,p),common(c,p[shuffle]),c.mean(0),p.mean(0),L[0,idx[::2]]-L[0,idx[1::2]]]);assert t.isfinite(s).all()
 return idx,s
start=time.time();I=[];S=[]
for x in X:
 i,s=score(x);I.append(i);S.append(s)
np.savez_compressed('p386.npz',ids=t.stack(I).cpu().numpy(),s=t.stack(S).cpu().numpy(),perm=shuffle.cpu().numpy());print('done',len(I),time.time()-start,flush=True)
