from audit import *
rows=[['ext','predictor','measure','matching','n','gap','lo','hi','positive','classes','gain','loss']]
for k in (0,1):
 p=A.parent/f'P350/residual350a/{k}';m,y,x=read(p);ap=x[:,1:,0];dd=ap[:,0];pot=ap.max(1)-dd
 z=np.load(A/f'{k}.npz');s=z['scores'];assert np.isfinite(s).all() and float(z['drift'])<1e-5
 cv=np.load(A.parent/f'P370/{k}.npz');v=cv['values'].astype(float)*100;assert np.array_equal(y,cv['y'])
 chosen=np.take_along_axis(v[:,:,::-1],v.argmax(3)[...,None],axis=3).mean(2)[:,:,0];edge=chosen[:,0]-chosen[:,2]
 for j,nm in enumerate(['full','query','cls','entropy']):
  for measure,a,mask in [('potential',pot,y>=0),('edge',edge,cv['w']>=0),('base',dd,y>=0)]:
   pairs=[];raw=[]
   for c in np.unique(y[mask]):
    ix=np.flatnonzero(y==c);ix=ix[np.argsort(s[ix,j],kind='stable')];assert len(ix)==40
    lo,hi=ix[:20],ix[20:];raw.extend(zip(hi,lo));hi=hi[np.argsort(dd[hi])];lo=lo[np.argsort(dd[lo])];l=h=0
    while h<len(hi) and l<len(lo):
     i,u=hi[h],lo[l]
     if dd[i]+2<dd[u]:h+=1
     elif dd[u]+2<dd[i]:l+=1
     else:pairs.append((i,u));h+=1;l+=1
   for label,b in [('half',raw),('matched',pairs)]:
    i,u=np.array(b).T;assert np.array_equal(y[i],y[u]) and len(np.unique([i,u]))==2*len(i)
    if label=='matched':assert abs(dd[i]-dd[u]).max()<=2
    val=ci(a[i]-a[u],y[i]);rows.append([k+1,nm,measure,label,len(i),*val]);
    if j in (0,3):print(k+1,nm,measure,label,len(i),np.round(val[:3],4))
table(A/'results.csv',rows)
