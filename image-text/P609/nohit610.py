from audit import *
rows=[['ext','n','classes','stat','sibling','other','delta','lo','hi']]
for k in range(2):
 z=np.load(A/f'assess609v{k}.npz');y=z['y'];ix,sid=np.unique(z['src'],return_inverse=True);n=np.bincount(sid);v=z['rows'].astype(float);miss=v[:,1,1]==0;use=miss&(n[sid]>1);Y=y[use]
 assert len(set(zip(sid,y)))==len(ix);num=np.bincount(y);classes=np.unique(Y);assert use.any()
 print(k+1,'miss',miss.sum(),'eligible',use.sum(),'loss fraction',miss.sum()/sum(1-v[:,1,0]),'class count',len(classes))
 sy=np.bincount(sid,y)/n;sy=sy.astype(int);assert (sy[sid]==y).all()
 for name,x in [('anyhit',100.*(~miss)),('AP200',100*v[:,1,0]),('APall',100*v[:,0,0])]:
  b=np.bincount(sid,x);peer=(b[sid][use]-x[use])/(n[sid][use]-1);other=((np.bincount(sy,b/n)[y]-b[sid]/n[sid])/(np.bincount(sy)[y]-1))[use]
  a=[k+1,use.sum(),len(classes),name,peer.mean(),other.mean(),*ci(peer-other,Y)[:3]];rows.append(a);print(name,np.round(a[4:],3))
 w=v[use,0,2];s,t=v[use,0,3:7].reshape(-1,2,2).mean(1).T
 b=np.random.default_rng(42).choice(classes,(10000,len(classes)));C=lambda x:np.bincount(Y,w*x,minlength=len(num));d=C(s-t);den=C(1);r=np.percentile(100*d[b].sum(1)/den[b].sum(1),[2.5,97.5]);a=[k+1,use.sum(),len(classes),'strict_all_repair',100*C(s).sum()/sum(w),100*C(t).sum()/sum(w),100*sum(d)/sum(w),*r];rows.append(a);print(a)
table(A/'nohit610.csv',rows)
