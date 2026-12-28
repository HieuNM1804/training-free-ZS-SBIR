from audit import *
rows=[['split','set','N','term','change','lo','hi','contribution','L','H','wins','C','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P412/{k}.npz');i=z['idx'];y=z['y'];s=z['scores'][:,k].astype(float)*100
 assert np.array_equal(y,b['y']) and np.array_equal(i,np.flatnonzero(b['hit'][:,0]&b['hit'][:,2]))
 err=abs(s[:,[0,2]]-b['scores'][i,k][:,[0,2]].astype(float)*100);print(k+1,len(i),'err',err.max());assert err.max()<1e-5
 dd,name,key,rest=s.T;a=(name-dd+key-rest)*.5;r=(rest-dd+key-name)*.5
 assert np.allclose(a+r,key-dd)
 for tag,mask in [('all',i>=0),('up',z['ranks'][:,0]>z['ranks'][:,1]),('flat',z['ranks'][:,0]==z['ranks'][:,1]),('down',z['ranks'][:,0]<z['ranks'][:,1])]:
  ix=i[mask];print(tag,len(ix),'median probability',np.median(z['mass'][mask],axis=0))
  for term,t in [('name',a),('rest',r),('rest-name',r-a),('total',key-dd)]:
   f=np.zeros(len(y));f[ix]=t[mask];line=[k+1,tag,len(ix),term,*ci(t[mask],y[ix])[:3],*ci(f,y)];rows.append(line);print(term,np.round(line[4:10],4))
table(A/'mediation.csv',rows)
