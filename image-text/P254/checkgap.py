from audit import *
for k in range(2):
 p=A/'nested254a'/str(k)
 if not (p/'checksums.json').is_file():continue
 m,y,x=read(p);_,b,v=read(A.parent/'P253/box253a'/str(k));assert np.array_equal(y,b)
 a=x[:,3,0]-v[:,4,0];i=np.argmax(abs(a));print('diff >1',sum(abs(a)>1),' >.1',sum(abs(a)>.1),' >.001',sum(abs(a)>.001),'worst',i,m['names'][y[i]],a[i],x[i,3,:4],v[i,4,:4]);print('logit',x.shape);print('class all 601raw normalized tail')
 for j,n in enumerate(m['names']):print(n,*np.round(x[y==j,1:5,0].mean(0),2))
