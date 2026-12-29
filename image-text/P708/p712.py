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


Q=load('q');p=np.load('p711.npz');v=p['v'];assert np.array_equal(p['idx'],idx) and np.array_equal(p['y'],y)
words,inv=np.unique(v[:,2].astype(int),return_inverse=True);ranks=[];scores=[]
for q in Q:
 z=t.stack([90*(x@T.T) for x in q]);s=z[:,words];scores.append(s.cpu().numpy());rank=(z[0][None,:]>s[0,:,None]).sum(1)+1;ranks.append(rank.cpu().numpy())
ranks=np.array(ranks);scores=np.array(scores);assert np.array_equal(ranks[v[:,0].astype(int),inv],v[:,3]);r=[]
for ix,row in enumerate(v):
 i=int(row[0]);j=inv[ix];h=y!=y[i];a=ranks[:,j];b=scores[:,:,j];groups=[h,h&(a>512),h&(a>512)&(np.abs(np.log(a/a[i]))<=np.log(1.05))];vals=[]
 for m in groups:
  diff=np.c_[a-a[i],b[i]-b];vals.append(np.r_[m.sum(),np.sign(diff[m]).sum(0)])
 r.append(vals)
np.savez_compressed('p712.npz',v=np.asarray(r,dtype=np.int32),source=v[:,:4],y=y,idx=idx);print('done')
