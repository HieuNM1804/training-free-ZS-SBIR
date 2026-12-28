from audit import *
import itertools
rows=[['ext','pairs','ties','max_error','max_product_error']]
for k in (0,1):
 z=np.load(A.parent/f'P449/{k}.npz');L=np.load(A.parent/f'P460/logs{k}.npz');s=z['sel'];y=z['y'];w=z['wrong'];Q=L['p'][s].astype(float);Y=L['y'];T=np.array([np.unique(L['w'][Y==c]).item() for c in range(Q.shape[1])])
 ok=np.isfinite(z['auc'][0,33])&(T[w]>=0);i,j=np.nonzero(ok[:,None]&(w[:,None]==w)&(y[:,None]!=y));n=len(i);K=np.stack((y[i],y[j],w[i]))
 def pairs(P,op):return np.stack([op(P[i,K[a]],P[j,K[b]]) for a,b in itertools.permutations(range(3),2)])
 p=pairs(Q,np.multiply);d=pairs(np.log(Q),np.add);best=p==p.max(0);assert np.array_equal(best,d==d.max(0))
 hit=best[0]/best.sum(0);u=np.bincount(i,hit,minlength=len(s))[ok]/np.bincount(i,minlength=len(s))[ok];v=100*u.mean();r=next(x for x in csv.DictReader((A/'scores.csv').open()) if x['ext']==str(k+1) and x['subset']=='all' and x['test']=='actual');e=abs(v-float(r['value']));assert e<1e-10
 ep=np.abs(d-np.log(p)).max();print(k,ok.sum(),n,v,e,ep);rows.append([k+1,n,int((best.sum(0)>1).sum()),e,ep])
table(A/'validation.csv',rows)
