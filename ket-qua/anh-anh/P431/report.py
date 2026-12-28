from audit import *
from collections import defaultdict
rows=[['split','feat','outcome','n','avg_diff','low','high','wins','C','positive','negative']]
for k in range(2):
 p=A.parent;f=np.load(A/f'{k}.npz');b=np.load(p/f'P376/{k}.npz');src=np.load(p/f'P291/source{k}.npz');y=b['y'];q=b['ranks'][:,0];s=src['src'];a=f['a'];m=a[:,:49];n=m.sum(1).astype(float);L=json.loads((p/'P376/checks.json').read_text())[k];M=json.loads((p/f'P288/rank288a/{k}/done.json').read_text())
 assert len(s)==L['n'] and np.array_equal(src['y'],y) and (s>=0).all() and str(f['qsha'])==L['qsha']==M['qsha'] and str(f['model'])==M['model']
 print(k,n.min(),np.median(n),n.max(),sum(n==0));d=np.stack(np.unravel_index(np.arange(49),(7,7)),1)-3;mu=m@d.astype(float)/np.maximum(n,1)[:,None];off=np.linalg.norm(mu,axis=1);r=np.sqrt(np.maximum(0,(m@(d*d).sum(1).astype(float))/np.maximum(n,1)-off**2)).round(7)
 outcomes=[('ap',100*b['scores'][:,k,0].astype(float)),('hit',100.*(q<=32)),('log2rank',np.log2(np.maximum(1,q)))]
 for nm,v,block in [('n',n,n*0),('r',r,n*0),('off',off,n*0),('r|n',r,n),('n|r',n,np.rint(r)),('off|n',off,n)]:
  groups=defaultdict(list)
  for i in np.where(n>0)[0]:groups[s[i],block[i]].append(i)
  ids=[];ds=[]
  for (u,_),ix in groups.items():
   x=v[ix];j=np.array(ix);assert len(set(y[ix]))==1
   if x.max()-x.min()<1e-6:continue
   ids.append(u);ds.append([y[j[0]],q[j[0]]>0,x.max()-x.min(),*[w[j[x==x.max()]].mean()-w[j[x==x.min()]].mean()for _,w in outcomes]])
  # Every source has equal weight even if more than one block was eligible.
  unique,rev=np.unique(ids,return_inverse=True);d=np.asarray(ds);assert d.shape[1]==6
  vals=np.stack([np.bincount(rev,t)/np.bincount(rev) for t in d.T],axis=1);assert np.allclose(vals[rev,0:2],d[:,0:2]);
  for j,metric in enumerate(['contrast','ap','hit','log2rank']):
   ok=vals[:,1]>0 if j>1 else np.ones(len(vals),bool)
   row=[k+1,nm,metric,ok.sum(),*ci(vals[ok,j+2],vals[ok,0])];rows.append(row);print(k+1,nm,metric,ok.sum(),np.round(row[4:7],3))
table(A/'geometry.csv',rows)
