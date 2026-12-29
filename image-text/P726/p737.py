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
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].mean(1),hit[:,0]])
f=np.load('fresh.npz');path=Path('q720.bin');assert str(f['h'])==hashlib.sha256(path.read_bytes()).hexdigest()
Q2=t.from_numpy(np.memmap(path,mode='c',dtype='<f4').reshape(-1,4,512)).cuda();Q=t.cat([load('q'),Q2]);labels=np.r_[y,f['y']];assert len(Q)==len(labels)

H=post(P[:N,0]);pi=H.argmax(1);ids=labs.cuda();out=[];checks=[];nc=int(ids.max())+1;one=t.nn.functional.one_hot(ids,nc).float();start=__import__('time').time()
for i,q in enumerate(Q[:,1]):

 w=post(q);top=w.topk(2).indices;u=w.repeat(2,1);u.scatter_(1,top[:,None],0.);v=u/u.sum(1,keepdim=True)
 scores=t.cat([H@t.cat([w[None],u,v]).T,(P[:N,0]@q)[:,None]],1).T.contiguous();kd=((1+scores)*.5).clamp(t.finfo(t.float32).eps,1.)
 pos=ids==int(labels[i]);bad=kd.masked_fill(pos[None],-1).topk(200).indices;counts=one[bad].sum(1);win=counts[0].argmax();sh=(counts*(counts-1)).sum(1)/39800
 hit=pos[kd.topk(cut).indices].float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1,device='cuda')).sum(1)/hit.sum(1).clamp_min(1)
 old=t.zeros(N,device='cuda');old[bad[0]]=1.;ov=old[bad].mean(1);out.append(t.stack([ap,sh,counts[:,win]/200,counts.max(1).values/200,ov,hit[:,:200].mean(1)],1).cpu().numpy())
 if i in [0,len(y)-1,len(y),len(labels)-1]:
  e=metrics.evaluate_batch([(row,int(labels[i]))for row in scores.cpu()],labs,200 if k else 0,200);checks.append(float(abs(e[:,0]-ap.cpu()).max()))
 if i%500==0:print(i,flush=True)
assert np.isfinite(out).all() and max(checks)<.003
np.savez_compressed('p737.npz',v=np.stack(out),y=labels,idx=idx,extra=f['idx'],psha=meta['psha'],gallery=meta['gallery'],qsha=meta['qsha'],model=cache['sha'],checks=checks);print('done')
