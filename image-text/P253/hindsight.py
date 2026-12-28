from audit import *
rows=[['split','family','n','n_variants','hindsight','ci_lo','ci_hi','below50','below80','loss_below50','loss_below80','best_fixed','mean_delta']]
for k in [0,1]:
 m,y,x=read(A.parent/'P241/pair241a'/str(k));u=x[:,1:5,0];n=len(y)
 for family,p,j in [('native_or_route',None,None),('with_prompt','P249/med249a',slice(2,None)),('with_oi','P243/oi243a',slice(1,5)),('with_box','P253/box253a',slice(1,5))]:
  if p:
   q=A.parent/p/str(k)
   if not(q/'checksums.json').exists():continue
   b,c,z=read(q);assert np.array_equal(c,y) and all(b[v]==m[v] for v in ('psha','gallery','qsha','model'));u=np.column_stack((u,z[:,j,0]))
  top=u.max(1);best=u.mean(0).max();r=[k+1,family,n,u.shape[1],*ci(top,y)[:3],int(sum(top<50)),int(sum(top<80)),((100-top)*(top<50)).mean(),((100-top)*(top<80)).mean(),best,top.mean()-best];rows.append(r);print(family,k+1,np.round(r[3:],3))
table(A/'hindsight.csv',rows)
