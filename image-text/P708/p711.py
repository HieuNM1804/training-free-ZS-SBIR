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

Q=load('q');base=np.load('p705.npz');other=np.load('p700.npz');assert np.array_equal(base['idx'],idx) and np.array_equal(other['y'],y) and np.array_equal(other['idx'],idx)
w=base['w'].astype(int);ix=np.arange(len(Q));rows=[]
for f in [0,1]:
 a=other['v'][:,f,:,0].astype(float)*100;b=other['v'][:,1-f,:,0].astype(float)*100
 for c in np.unique(y):
  m=ix[y==c];words,inv,cnt=np.unique(w[m].flatten(),return_inverse=True,return_counts=True);r=inv.reshape(-1,32);val=np.zeros(len(cnt));val[inv]=a[m,1:].flatten();test=np.zeros(len(cnt));test[inv]=b[m,1:].flatten();assert np.array_equal(val[r],a[m,1:]) and np.array_equal(test[r],b[m,1:]);gain=(a[m,1:]-a[m,:1]).clip(0);tot=np.bincount(inv,gain.flatten(),minlength=len(val))
  for j,i in enumerate(m):
   h=r[j];n=cnt.copy();n[h]-=1;d=tot.copy();d[h]-=gain[j];d[n==0]=-np.inf;tgt=np.lexsort((words,-val,-n,-d))[0];word=words[tgt]
   scores=t.stack([90*(x@T.T) for x in Q[i]]);rank=(scores>scores[:,word,None]).sum(1)+1
   assert (rank[0].item()<=32)==(word in w[i]);rows.append([i,f,word,*rank.tolist(),(test[tgt]-b[i,0])*(val[tgt]>a[i,0]),test[tgt]-b[i,0]])
np.savez_compressed('p711.npz',v=rows,idx=idx,y=y);print('done')
