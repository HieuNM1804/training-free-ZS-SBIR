import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y) and len(P)==N+1328
Q=load('q');base=[];vals=[];checks=[]


B=post(P[:N,0]);out=[];checks=[]
for i,q in enumerate(Q):
 z=90*(q[0]@T.T);u=z.softmax(0);a,w=z.topk(32);p=u[w].double();b=B[:,w].double().T;raw=B@u;delta=(p[0]-p[:,None])*(b-b[0]);sc=raw.double()[None]+delta
 if i in [0,len(Q)-1]:
  h=u.double().expand(32,-1).clone();l=t.arange(32,device='cuda');h[:,w[0]]=p;h[l,w]=p[0];err=(h@B.double().T-u.double()@B.double().T-delta).abs().max().item();checks.append(err);assert err<1e-10
 score=(sc.float().cpu()+1)*.5;o=score.topk(cut).indices;hit=(labs[o]==int(y[i])).double();c=hit.cumsum(1);ap=(c*hit/(t.arange(cut)+1)).sum(1)/c[:,-1].clamp_min(1)
 ids=(q[1:4]@T[w].T).argmax(1);out.append(np.r_[ap.numpy(),(a[0]-a).cpu().numpy(),ids.cpu().numpy(),p.cpu().numpy()]);
 if i%250==0:print(i,flush=True)
np.savez_compressed('p697.npz',v=out,checks=checks,y=y,idx=idx);print('done')
