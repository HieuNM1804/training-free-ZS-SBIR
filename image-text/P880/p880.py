import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
R=load('ref')[:,1].view(83,16,2,512).double();T=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0].double();T=90*(T-T.mean(0));U=R[1-k::2];J=np.arange(k,83,2)
assert len(T)==32875 and cache['refsha']=='494d45ea7b7d7bb6efb1d6b6389b9fe91ccacfd6b75b0d4580d402fc92b7da15'
def moment(mate):
 d=((U[:,:,0]-mate)/2).flatten(0,1);h=d.T@d/len(d);return h,((T@h)*T).sum(1)
C,D=moment(U[:,:,1]);F,G=moment(U[:,:,1].roll(1,1));stats=[];checks=[]
for x in R[k::2]:
 a,b=(x@T.T).unbind(1);m=((a+b)/2).softmax(1);Y=(a.softmax(1)+b.softmax(1))/2-m
 def B(z):return .5*m*(z-(m*z).sum(1,keepdim=True))
 def obs(h,d):return B(d-2*(m@T@h@T.T))
 u=(a-b)/2;z=(u-(m*u).sum(1,keepdim=True)).square();v=B(z)
 out=t.stack([0*Y,B(D),obs(C,D),obs(F,G),v],1);y=Y[:,None];err=(out-y).square().sum(2);dot=(out*y).sum(2);mag=out.square().sum(2)
 stats.append(t.stack([err,dot,mag],-1).cpu().numpy());checks.append(float(out.sum(2).abs().max()))
np.savez_compressed('p880.npz',stats=stats,checks=checks,ids=J,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
