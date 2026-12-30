from pathlib import Path
import numpy as np,torch as t,hashlib,sys,time
from tf_sbir import metrics
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=np.load('p1032.npz');b=np.load('p1034.npz');p=np.load('labels.npz')['p'];N=len(p);y=a['y'];assert sha('scores1032.npy')==str(a['scores']) and sha('cov1034.npy')==str(b['saved'])
S=np.load('scores1032.npy');U=np.load('cov1034.npy');P=t.tensor(p);out=[];checks=[]
for i,c in enumerate(y):
 scores=t.tensor(np.stack([S[i],U[i]]));kd=((scores+1)*.5).clamp(min=t.finfo(scores.dtype).eps,max=1);z=kd.topk(200 if k else N).indices.numpy();v=p[z]==c
 r,s=[np.where(w)[0]+1 for w in v];h,l=len(r),len(s);m=min(h,l);j=np.arange(1,m+1);d=(j/s[:m]-j/r[:m])/max(h,l,1)
 direct=np.array([((np.arange(len(a))+1)/a).sum()/max(len(a),1) for a in (r,s)])
 checks.append(abs(direct-np.array([a['ap'][i,0],b['ap'][i,0]])))
 hits=[set(z[u,:200][v[u,:200]])for u in (0,1)]
 base0,alt0=map(int,v[:,0]);extra=metrics.evaluate_batch([(scores[0],int(c)),(scores[1],int(c))],P,200,200).numpy()[:,0]
 out.append([h,l,base0,alt0,d[:1].sum(),d[1:10].sum(),d[10:].sum(),direct[1]-direct[0]-d.sum(),len(hits[1]-hits[0]),len(hits[0]-hits[1]),*extra])
print('max errors',np.max(checks));assert np.max(checks)<1e-5
np.savez_compressed('p1035.npz',y=y,idx=a['idx'],out=out,err=checks,code=sha(__file__),ref=sha('p1034.npz'),elapsed=time.time()-start);print('done')
