from audit import *
rows=[['ext','group','n','dd','best32','betterDD','extra512','extraAll','betterDDafter32','below80','reach80outside','ceilingDDor32','lo','hi']];half=[]
for k,n in enumerate((14179,12694)):
 z,b,f=[np.load(A.parent/f'P{j}/{k}.npz')for j in (301,376,302)];y=b['y'];assert len(y)==n and all(np.array_equal(q['y'],y) for q in [z,f]);w=z['w'][y];h=z['h'];v=z['v'].astype(float)*100;dd=100*b['scores'][:,k,0].astype(float);a=v[:,2];u=z['whole'].astype(float)*100;r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];hit=(h==w[:,None]).any(1);assert np.array_equal(hit,(r>0)&(r<=32))and (u>=a-1e-4).all()
 for tag,i in [('all',y>=0),('hit',hit),('near',(r>32)&(r<=512)),('deep',r>512),('absent',r<1)]:
  row=[k+1,tag,i.sum(),dd[i].mean(),a[i].mean(),(i&(a>dd)).sum(),(i&(a<=dd)&(v[:,3]>dd)).sum(),(i&(a<=dd)&(u>dd)).sum(),(i&(a<=dd)&(u>dd+.0001)).sum(),(i&(a<80)).sum(),(i&(a<80)&(u>=80)).sum(),*ci(np.maximum(a,dd)[i],y[i])[:3]];rows.append(row);print(k+1,tag,np.round(row[2:],3))
 S=f['ap'][:,h,y[:,None]];m=h!=w[:,None];S0=np.where(m[None],S,-1);j=np.arange(n);gain=np.array([S[1-t,j,S0[t].argmax(1)] for t in (0,1)])
 assert (w[:,None]!=h[j,S0.argmax(2)].T).all();assert np.array_equal(np.array([S[1-t,j,S[t].argmax(1)] for t in (0,1)]),f['x'][:,:,3])
 for role,vv in [('DD',f['x'][:,:,0]),('any',f['x'][:,:,3]),('no-name',gain)]:
  q=[k+1,role,*ci(100*vv.mean(0).astype(float),y)[:3]];half.append(q);print(q)
table(A/'counts.csv',rows);table(A/'half.csv',[['ext','role','mean','lo','hi'],*half])
