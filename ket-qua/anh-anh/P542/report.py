from audit import *
rows=[['ext','scope','selector','metric','mean','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P540/terms{k}.npz');assert all(np.array_equal(a[j],b[j])for j in ('proposals','idx','psha','qsha','choice','side','y','w'));assert np.array_equal(a['v'][:,:,:,:33],b['v']);y=a['y'];v=a['v'][:,:,0].astype(float)*100;n=len(y);i=np.arange(n);h=a['proposals'];label=h==a['w'][:,None]
 for scope,ts in [('full',[2]),('halves',[0,1])]:
  for tag in ['uniform','P538','top1']+(['oracle','oracleNoName']if scope=='halves'else []):
   z=[]
   for t in ts:
    D=v[:,t,0];r,m,c=np.split(v[:,t,1:],3,axis=1)
    if tag=='uniform':R,M,C=[x.mean(1)for x in (r,m,c)]
    else:
     if tag=='P538':j=a['choice'][:,0]
     elif tag=='top1':j=np.zeros(n,int)
     else:j=np.where(label if tag=='oracleNoName'else False,-1,v[:,1-t,1:33]).argmax(1)
     R,M,C=[x[i,j]for x in (r,m,c)]
    own=(M-D+R-C)/2;other=R-D-own;assert np.allclose(own+other,R-D)
    z.append(np.stack([D,R,M,C,own,other,R-D,R-M-C+D]))
   data=np.mean(z,axis=0);print(k+1,scope,tag,np.round(data.mean(1),3))
   for key,x in zip(['DD','route','mass','rest','mass_phi','rest_phi','delta','interaction'],data):rows.append([k+1,scope,tag,key,*ci(x,y)])
table(A/'effects.csv',rows)
