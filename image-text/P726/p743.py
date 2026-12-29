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

X=T.double();X=X-X.mean(0);M=X.T@X;e,V=t.linalg.eigh(M);J=t.randperm(512,device='cuda');d=t.ones(512,dtype=t.float64,device='cuda');d[J[:256]]=-1;R=(V*d)@V.T;W=X@R;U=W.float()
err=float((X[:512]@X.T-W[:512]@W.T).abs().max());cov=float((U.double().T@U.double()-M).norm()/M.norm());print('error',err,cov,flush=True);assert err<1e-9 and cov<1e-6
C=t.cov(T.double().T);C=(C/t.linalg.eigvalsh(C).max()).float();G=P[:N,0];A=t.empty_like(H);B=t.empty_like(H)
def null(X,p):
 logits=90*(X@U.T);r=logits.argsort(-1,descending=True);v=p.sort(-1,descending=True).values
 return logits.softmax(-1),t.empty_like(v).scatter_(-1,r,v)
for j in range(0,N,256):
 l=slice(j,j+256);A[l],B[l]=null(G[l],H[l]);assert t.equal(H[l].sort(1).values,B[l].sort(1).values)
L2=t.arange(1,cut+1,device='cuda');print('ready',err,flush=True)
for i,q in enumerate(Q[:,1]):
 w=post(q);a,b=null(q,w);s=t.stack([H@w,A@a,B@b,G@q,G@(C@q)]);kd=((1+s)*.5).clamp(t.finfo(t.float32).eps,1.)
 assert t.equal(b.sort().values,w.sort().values)
 pos=ids==int(labels[i]);bad=kd.masked_fill(pos[None],-1).topk(200).indices;counts=one[bad].sum(1);pairs=(counts*(counts-1)).sum(1)/39800
 results=metrics.evaluate_batch([(row,int(labels[i])) for row in s.cpu()],labs,200 if k else 0,200)
 hits=pos[kd.topk(cut).indices].float();ap=(hits*hits.cumsum(1)/L2).sum(1)/hits.sum(1).clamp_min(1)
 checks.append(abs(results[:,0]-ap.cpu()).numpy());out.append(np.stack([results[:,0].numpy(),pairs.cpu().numpy(),results[:,1].numpy(),counts.max(1).values.cpu().numpy()/200],1))
 if i%500==0:print(i,flush=True)
print('max KD differences',np.max(checks,0),flush=True);assert np.isfinite(out).all()
np.savez_compressed('p743.npz',v=np.stack(out),y=labels,idx=idx,extra=f['idx'],psha=meta['psha'],gallery=meta['gallery'],qsha=meta['qsha'],model=cache['sha'],checks=checks,gram=err,cov=cov,rotation=hashlib.sha256(R.cpu().numpy().tobytes()).hexdigest());print('done')
