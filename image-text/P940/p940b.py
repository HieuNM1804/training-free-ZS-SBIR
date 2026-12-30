import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])

sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha']) and np.array_equal(cap['y'],y)

ref=np.load('p933.npz');assert sha('probe933.bin')==str(ref['cache']) and sha(root/f'frozen{k}.pt')==str(ref['text']) and np.array_equal(idx,ref['idx']) and np.array_equal(y,ref['y'])

b=np.load('p934.npz');assert str(b['ref'])==sha('p933.npz');W=t.from_numpy(b['tops'].astype(np.int64)).cuda()

r=np.load('p935.npz');assert sha('p934.npz')==str(r['ref'])
files=['mapdd','mapparity','maprandom','log938smallparity','log938smallrandom'];assert all(sha(f+'.bin')==str(h)for f,h in zip(files,r['maps']))
S=t.stack([t.from_numpy(np.memmap(f+'.bin',mode='c',dtype='<f4').reshape(len(y),-1)[:,:32875]).cuda()for f in files]);X=[];Z=[];C=[];Y=t.from_numpy(y).cuda()
for i,w in enumerate(W[:,0]):
 m=S[:,:,w];d=m[...,::2]-m[...,1::2];dv=d[:1]-d[1:];other=Y!=Y[i];X.append(m[:,i]);Z.append(dv[:,other].sign().mean(1));C.append(dv[:,other].mean(1))
A=t.stack(X).cpu().numpy();assert np.array_equal(A[:,:3],r['control'].transpose(1,0,2));np.savez_compressed('p940b.npz',code=sha(__file__),ref=sha('p935.npz'),idx=idx,y=y,own=A,null=t.stack(Z).cpu().numpy(),avg=t.stack(C).cpu().numpy());print('done')
