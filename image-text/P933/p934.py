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
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)[N:,:3072];V=V.reshape(-1,6,512)
W=t.from_numpy(ref['words'].astype(np.int64)).cuda();d=[];tops=[]
for i,x in enumerate(V):
 z=t.from_numpy(x[[5,3]]).cuda()@T.T;d.append(z[:,W[i]]);tops.append(z.topk(32).indices)
A=t.from_numpy(np.memmap('probe933.bin',mode='c',dtype='<f4').reshape(len(idx),2,-1)).cuda();Y=t.from_numpy(y).cuda();P=[]
for i,w in enumerate(W):
 m=t.stack([A[:,1,w[0]],A[:,0,w[1]]],1)[Y!=Y[i]];P.append((m[...,::2]-m[...,1::2]).sign().mean(0))
np.savez_compressed('p934.npz',code=sha(__file__),ref=sha('p933.npz'),cache=str(cap['sha']),full=t.stack(d).cpu().numpy(),tops=t.stack(tops).cpu().numpy().astype('uint16'),prior=t.stack(P).cpu().numpy(),idx=idx,y=y);print('done')
