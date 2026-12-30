import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path as P
from tf_sbir import metrics
t.set_num_threads(1);k=int(sys.argv[1]);a=np.load('p1017.npz');b=np.load('p1014.npz');lab=t.from_numpy(np.load('labels.npz')['p']);n=len(lab);B=len(b['y'])//2;perm=a['perm'];sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
res=[]
for name,ref,idx,j in [('x00','x00',np.arange(n),0),('x10','x00',np.arange(n),0),('x12','x00',np.arange(n),0),('x21','x00',np.arange(n),0),('x20','x11',np.arange(n),B),('x30','x00',perm[:8000],0),('x40','x00',perm,0),('x40','x30',np.arange(8000),0)]:
 v=a[name][:len(idx)];z=a[ref][idx];order=lambda x:t.from_numpy((x+1)*.5).topk(200).indices.numpy();vs=order(v);zs=order(z);ids=np.arange(n) if len(idx)==n else perm[:8000];moved=np.argsort(-v,kind='stable');r=z[moved];rev=max(0.,float((r-np.minimum.accumulate(r)).max()));ap=metrics.evaluate_batch([(t.from_numpy(v),int(b['y'][j]))],lab[idx] if ref!='x30' else lab[perm[:8000]],200 if k else 0,200 if k else 100)[0,0].item();ap0=float(b['O'][j,0]) if len(idx)==n else -1;native=int(len(set(idx[vs])-set(order(a[ref])))) if len(idx)==n else -1
 res.append([max(abs(z-v)),rev,len(set(vs)-set(zs)),(vs!=zs).sum(),ap,ap0,native]);print(name,ref,res[-1])
np.savez_compressed('p1017c.npz',results=res,ref=sha('p1017.npz'),code=sha(__file__));print('done')
