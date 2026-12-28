from audit import *
rows=[['split','mode','n','scale','dd','raw','local','scale_only','change','L','H','excess','lo','hi','tie_dd','tie_local','tie_power','id1','id32']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');ref=np.load(A.parent/f'P334/exact{k}.npz');y=z['y'];x=z['ap'].astype('f8')*100;h=z['h'];c=z['c'];assert np.isfinite(x).all() and np.array_equal(y,ref['y']) and np.array_equal(z['idx'],ref['idx']);assert np.array_equal(z['ap'][0,:3],ref['ap'][[0,5,2]])
 for j in (0,1):
  a,b,v,t=x[j];row=[k+1,['KD','before_map'][j],len(y),np.median(c),*x[j].mean(1),*ci(t-a,y)[:3],*ci((a-t)-(b-v)*.5,y)[:3],*x[2+j,[0,2,3]].mean(1),(h[1,:,0]==h[2,:,0]).sum(),(np.sort(h[1],1)==np.sort(h[2],1)).all(1).sum()];rows.append(row);print(*[round(float(t),5) if type(t) in (float,np.float64,np.float32) else t for t in row])
table(A/'scale.csv',rows)
