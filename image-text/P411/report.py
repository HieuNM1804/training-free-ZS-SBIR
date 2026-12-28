from audit import *
rows=[['split','quantity','mean','lo','hi','up','classes','gain','loss']]
for k,m in enumerate(json.loads((A/'counts.json').read_text())):
 z=np.load(A.parent/f'P376/{k}.npz');meta=json.loads((A.parent/f'P376/encoded{k}.json').read_text('utf-8-sig'));y=z['y'];s=z['scores'].astype(float)[:,:,[0,2]]
 assert all(str(z[j])==m[j] for j in ['gallery','psha']) and meta['qsha']==m['qsha'] and sum(m['counts'])==m['n']
 assert len(y)==[14179,12694][k] and np.isfinite(s).all()
 M=np.array(m['counts'])[y,None];a,p,c=s[:,0],s[:,1],s[:,2]*200;h=np.rint(c);assert abs(c-h).max()<1e-4 and np.all(h<=M) and np.all(p[h==0]==0)
 r=h/M;H=p*r;T=a-H;assert T.min()>-1e-5 and (T-(1-r)).max()<1e-5
 def delta(x):return (x[:,1]-x[:,0])*100
 f=delta(p)*r.mean(1);g=delta(r)*p.mean(1)
 assert np.allclose(f+g,delta(H)) and np.allclose(delta(H)+delta(T),delta(a))
 for name,v in [('dAP_all',delta(a)),('dAP_200',delta(p)),('dHead',delta(H)),('dTail',delta(T)),('shape',f),('coverage',g),('head_DD',H[:,0]*100),('tail_DD',T[:,0]*100)]:
  row=[k+1,name,*ci(v,y)];print(k+1,name,np.round(row[2:5],5));rows.append(row)
table(A/'parts.csv',rows)
