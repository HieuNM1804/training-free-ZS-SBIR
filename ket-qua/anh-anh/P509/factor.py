from pathlib import Path
import numpy as np,sys,torch as t,hashlib
t.set_num_threads(2);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);a=np.load('eval.npz');y=t.from_numpy(a['q']).long();g=t.from_numpy(a['p']).long();C=len(a['w']);n=len(g)
p=np.fromfile('posterior_p.bin','<f4').reshape(n,32875);q=t.from_numpy(np.fromfile('posterior_q.bin','<f4').reshape(len(y),32875));group=np.array([int(hashlib.sha256(b'42'+v.tobytes()).hexdigest()[-1],16)%2 for v in p]);p=t.from_numpy(p);ids=q.topk(512).indices[:,:32];perm=t.from_numpy(np.random.default_rng(42).permutation(len(q)));i=t.arange(len(q));data=[];DD=[]
# Retain statistics for the selected coordinates only (never use for inference).
X=t.tensor(np.load('eval.npz')['w']);uniq,ix=t.unique(ids[:,0],return_inverse=True);hist=t.zeros(len(uniq),C,dtype=t.float64);hist.index_add_(0,ix,t.nn.functional.one_hot(y,C).double());B=[];out=[]
for side in range(2):
 ph=p[group==side].T.contiguous();labs=g[group==side];l=200 if k else len(labs);r=t.arange(1,l+1).float().cuda();ap=[];hits=[];ties=[]
 for off in range(0,len(ph),512):
  vals,idx=((1+ph[off:off+512])*.5).topk(l,sorted=True);gy=labs[idx].cuda();h=t.nn.functional.one_hot(gy,C).float();cnt=h.sum(1);ap.append(((h.cumsum(1)*h/r[None,:,None]).sum(1)/cnt.clamp_min(1)).cpu());hits.append(cnt.cpu());ties.append((vals[:,0]==vals[:,1]).numpy())
 B.append((t.cat(ap),t.cat(hits),t.tensor(np.concatenate(ties))))
for side in range(2):
 S,cnt,_=B[side];P=S.double();Q=cnt.double();zs=[]
 for h in hist.split(96):
  v=h@P.T;b=h@Q.T;ties=v==v.max(1).values[:,None]
  zs.append(t.stack([v.argmax(1),b.masked_fill(~ties,-1).argmax(1),b.argmax(1),ties.sum(1)],1))
 choices=t.cat(zs)[ix];o=[]
 for j in choices.T[:3]:
  o.append(t.stack([j,*[v for a,b,c in (B[side],B[1-side])for v in (a[j,y],b[j,y])],choices[:,3]],1).numpy())
 out.append(o)
np.savez_compressed('p509.npz',out=out,y=y,group=group,top=ids[:,0]);print('done',flush=True)