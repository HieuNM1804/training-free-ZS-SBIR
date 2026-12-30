from pathlib import Path
import numpy as np,torch as t,sys,time,hashlib
start=time.time();k=int(sys.argv[1]);t.set_num_threads(1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=np.load('labels.npz')['p'];N=len(p);cut=200 if k else N;out=[]
for tag,rep,trial in [('1039b' if not k else '1039','1032','1040'),('1041','1041','1042')]:
 b=np.load(f'p{tag}.npz');r=np.load(f'p{rep}.npz');ref=np.load('p'+trial+'.npz');y=b['y'];M=N+len(y)
 assert sha(f'scores{tag}.npy')==str(b['scores']) and sha(f'mu{tag}.bin')==str(b['mu'])
 meta=t.from_numpy(np.fromfile(f'mu{tag}.bin','<f4').reshape(M,2636)).cuda();F=t.nn.functional.normalize;mean=F(meta[:,:768]);final=F(meta[:,-512:])
 for i,(s,c)in enumerate(zip(np.load(f'scores{tag}.npy'),y)):
  a=(t.from_numpy(s)+1)*.5;z=a.topk(200).indices.numpy();z=z[p[z]!=c];v=np.where(p==c)[0]
  D=np.stack([np.log(s.astype(float)),(mean[:N]@mean[N+i]).cpu().numpy(),(final[:N]@final[N+i]).cpu().numpy()],1)
  d=(D[v,None]-D[z])/np.array([.05,.005,.005]);ok=(abs(d)<=1).all(2);idx=np.where(ok,(d*d).sum(2),np.inf).argmin(0)[ok.any(0)];neg=z[ok.any(0)];assert len(idx)==ref['out'][i,0,0]
  rank=np.empty(N,int);order=a.topk(cut).indices.numpy();rank[order]=np.arange(cut)
  if cut<N:
   rest=np.setdiff1d(np.arange(N),order);rank[rest[np.argsort(-a.numpy()[rest])]]=np.arange(cut,N)
  J=np.arange(1,len(v)+1);h=(rank[v]<cut).sum();B=rank[v]-np.argsort(np.argsort(rank[v]));ap=(J[:h]/(np.sort(rank[v])[:h]+1)).sum()/max(1,h);assert abs(ap-r['ap'][i,0])<1e-5
  def optimistic(lo,hi):
   assert (lo>=0).all() and (hi<=N-len(v)).all() and (lo<=B).all() and (B<=hi).all()
   r=J+np.sort(lo);w=J+np.sort(hi);nmin=int((w<=cut).sum());nmax=int((r<=cut).sum());assert nmin<=h<=nmax
   pr=np.r_[0,(J/r).cumsum()/J];return max(pr[nmin:nmax+1])
  ahead=rank[neg]<rank[v[idx]];num=np.bincount(idx,minlength=len(v));earlier=np.bincount(idx[ahead],minlength=len(v))
  pair=optimistic(B-earlier,B+num-earlier)
  earlier=np.searchsorted(np.sort(rank[neg]),rank[v]);endpoint=optimistic(np.where(num,0,B-earlier),np.where(num,N-len(v),B+len(neg)-earlier))
  assert ap<=pair+1e-9 and pair<=endpoint+1e-9
  out.append([b['idx'][i],c,ap,pair,endpoint,len(idx),ahead.sum(),(num>0).sum()])
 print(tag,len(out),round(time.time()-start,2))
Z=np.array(out);Z=Z[np.argsort(Z[:,0])];assert np.array_equal(Z[:,0],np.arange([14179,12694][k]))
np.savez_compressed('p1048.npz',out=Z,code=sha(__file__),elapsed=time.time()-start);print('done')
