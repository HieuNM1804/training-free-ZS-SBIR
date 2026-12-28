from audit import *
rows=[['split','n','term','change','lo','hi','contribution','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P376/{k}.npz');i=z['idx'];y=z['y'];r=b['ranks'][:,[0,2]];idx=np.flatnonzero((r.min(1)>32)&(r.min(1)<=512))
 assert np.array_equal(idx,i) and np.array_equal(r[i],z['ranks']) and np.array_equal(y,b['y']) and b['gridsha']==z['gridsha'] and b['psha']==z['psha']
 ab=z['scores'][:,k,:].astype(float)*100;err=abs(ab[:,[0,2]]-b['scores'][i,k][:,[0,2]].astype(float)*100);print(k+1,len(i),'err',err.mean(),err.max(),'mass',np.percentile(z['mass'],[10,50,90],axis=0))
 assert err.max()<1e-5
 dd,name,nat,other=ab.T;u=((name-dd)+(nat-other))*.5;v=((other-dd)+(nat-name))*.5
 assert np.allclose(u+v,nat-dd)
 for case,x in [('a',u),('r',v),('r-a',v-u),('total',nat-dd),('r_at_fixed_a',other-dd),('a_at_fixed_r',name-dd),('interaction',nat-other-name+dd)]:
  full=np.zeros(len(y));full[i]=x;line=[k+1,len(i),case,*ci(x,y[i])[:3],*ci(full,y)];print(case,np.round(line[3:9],6));rows.append(line)
table(A/'mediation.csv',rows)
