from audit import *
rows=[['split','scale','term','n','delta','lo','hi','wins','classes','gain','loss']]
for k in range(2):
 z=np.load(A/f'{k}.npz');q,l,b=[np.load(A.parent/f'P{p}/{k}.npz')for p in (301,302,376)];ix=z['ix'];y=z['y'];h=q['h'][ix];s=z['ap'].astype(float)*100
 assert np.array_equal(ix,np.flatnonzero((b['ranks']>32).all(1))) and np.array_equal(y,l['y'][ix]) and np.array_equal(z['g'],l['group']) and np.array_equal(h[:,0],z['h'])
 winner=np.take_along_axis(h[None],l['ap'][:,h,y[:,None]].argmax(2)[...,None],2)[:,:,0]
 assert np.array_equal(winner,z['w']) and np.isfinite(s).all()
 ref=l['x'][:,ix].astype(float)[:,:,[1,3]]*100;err=abs(s[:,:,:,[0,3]]-ref[:,:,None,:]);print('endpoint',k+1,err.max(),(err>1e-5).sum(),err.mean(),s.shape)
 assert err.max()<1e-4
 for j,name in enumerate(['dd','mean','rms']):
  start,plus,minus,end=s[:,:,j].mean(0).T;pos=(plus-start+end-minus)*.5;neg=(minus-start+end-plus)*.5;assert np.allclose(pos+neg,end-start)
  for tag,d in [('positive',pos),('negative',neg),('pos-minus-neg',plus-minus),('overall',end-start)]:
   line=[k+1,name,tag,len(y),*ci(d,y)];print(name,tag,np.round(line[4:7],4));rows.append(line)
table(A/'parts.csv',rows)
