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
 w=post(q);s=t.stack([H@w,P[:N,0]@q]);kd=((1+s)*.5).clamp(t.finfo(t.float32).eps,1.);top=kd.topk(200).indices
 # Below: audit after scores, no feedback to model
 pos=ids==int(labels[i]);neg=~pos;bad=kd.masked_fill(pos[None],-1).topk(200).indices
 names=w.topk(2).indices;counts=one[bad].sum(1);g=one[neg].sum(0);nn=g.sum();null=(g*(g-1)).sum()/nn/(nn-1)
 sh=(counts*(counts-1)).sum(1)/200/199;share=counts.max(1).values/200
 pref=(pi[bad][:,:,None]==names).float().mean(1);bg=(pi[neg][:,None]==names).float().mean(0)
 # Evaluate word shares for top two entries exactly without fetching 400x32875 every time.
 frac=(H[bad[:,:,None],names]*w[names])/s[0,bad].clamp_min(1e-30).unsqueeze(-1)
 v=t.stack([sh,sh-null,share,(counts>0).sum(1),pref[:,0],pref[:,1],pref[:,0]-bg[0],frac[:,:,0].mean(1),frac[:,:,1].mean(1),pos[top].float().mean(1)],1);out.append(v.cpu().numpy())
 if i%500==0:print(i,flush=True)
np.savez_compressed('p736.npz',v=np.stack(out),y=labels,idx=idx,extra=f['idx'],psha=meta['psha'],gallery=meta['gallery'],qsha=meta['qsha'],model=cache['sha']);print('done')
