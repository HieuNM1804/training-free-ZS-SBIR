from audit import *
rows=[['split','subset','control','n','usable','rankpairs','prior_contrast','lo','hi','wins','classes','positive','negative']]
for k in range(2):
 p=A.parent;b=np.load(p/f'P376/{k}.npz');z=np.load(A/f'{k}.npz');h=np.load(p/f'P301/{k}.npz');f=np.load(p/f'P302/{k}.npz');ids=h['h'].astype(int);y=b['y'];m,yp,_=read(p/f'P350/residual350a/{k}');j=m['indices'];pr=z['prior'].ravel();G=b['ranks']
 assert np.array_equal(y,f['y']) and np.array_equal(y,h['y']) and np.array_equal(yp,y[j]) and ids.shape==(len(y),32) and (ids>=0).all() and (ids<len(pr)).all()
 print(k,h.files,ids[:1,:5],G.min(),pr.shape)
 a=f['ap'][:,ids,y[:,None]].astype(float).mean(0)*100;d=a[:,::2]-a[:,1::2];hard=(G>32).all(1)
 assert np.array_equal((ids==b['w'][:,None]).any(1),(G[:,0]>0)&(G[:,0]<=32))
 for name,mask in [('all',np.ones(len(y),bool)),('miss32',hard),('not_miss32',~hard)]:
  for ctrl,v in [('prior',pr),('perm',pr[np.random.default_rng(42).permutation(len(pr))])]:
   sign=np.sign(v[ids[:,1::2]]-v[ids[:,::2]]);cls=[];out=[];weights=[];num=0
   for c in np.unique(y[mask]):
    ok=mask&(y==c);s=sign[ok];diff=d[ok];pos=(s>0).sum(0);neg=(s<0).sum(0);keep=(pos*neg)>0
    if not keep.any():continue
    num+=int((pos+neg)[keep].sum());l=((s>0)*diff).sum(0)/np.maximum(1,pos);r=((s<0)*diff).sum(0)/np.maximum(1,neg)
    cls.append(c);out.append(((l-r)[keep]/2).mean());weights.append(ok.sum())
   w=np.array(weights);cls=np.repeat(cls,w);o=np.repeat(out,w);row=[k+1,name,ctrl,mask.sum(),len(o),num,*ci(o,cls)];rows.append(row);print(row[:7],np.round(row[6:9],4))
table(A/'rank_pairs.csv',rows)
