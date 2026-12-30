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
a=np.load('p914.npz');assert str(a['scores'])==sha('scores914.npy');Z=np.load('scores914.npy',mmap_mode='c');base=np.load('p903.npz');out=[];err=[];check=[]
for i,x in enumerate(Z):
 v=t.from_numpy(x);c=int(y[i]);p=evaluate(v,c);kd=metrics.evaluate_batch([(row,c) for row in v],labs,200 if k else 0,200 if k else 100)[:,0];err.append(float(abs(kd-p[0]).max()))
 pos=v[:,labs==c].contiguous();neg=v[:,labs!=c].sort(dim=1).values.contiguous();lo=t.searchsorted(neg,pos);hi=t.searchsorted(neg,pos,right=True);auc=(lo+hi).double().mean(1)/(2*neg.shape[1]);
 if i%100==0:
  a1=pos[:,:5,None];b1=neg[:,None,:];direct=((a1>b1).double()+.5*(a1==b1).double()).mean((1,2));est=(lo[:,:5]+hi[:,:5]).double().mean(1)/(2*neg.shape[1]);check.append(float(abs(direct-est).max()));print(i)
 out.append(t.stack([kd,p[1],p[2],auc]).numpy())
out=np.array(out);drift=abs(out[:,0,[3,6]]-base['v'][:,0,[2,1]]).max();print(drift,max(err),max(check));assert max(err)<2e-5 and drift<2e-5 and max(check)<1e-12
np.savez_compressed('p915.npz',src=sha('p914.npz'),code=sha(__file__),err=err,auc_check=check,drift=drift,D=out,y=y,idx=idx);print('done')
