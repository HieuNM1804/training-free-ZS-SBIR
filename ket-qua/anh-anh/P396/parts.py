from audit import A,np,ci,table
rows=[['split','contrast','delta','lo','hi','wins','C','gain','loss']]
geometry=[['split','N','energy_p05','energy_median','energy_p95','cos_median','max_identity_error','max_D_drift','frac_gt_90']]
for k in range(2):
 z=np.load(A/f'{k}.npz');y=z['y'];g=z['gain'].astype(float);q,e,f,d,perm,same=z['scores'][:,k].astype(float).T*100
 old=np.load(A.parent/f'P395/{k}.npz');assert np.array_equal(y,old['y'])
 assert np.isfinite(g).all() and g[:,2].max()<2e-5 and len(g)==len(q)
 geo=[k+1,len(y),*np.percentile(g[:,0],[5,50,95]),np.median(g[:,1]),np.max(g[:,2]),abs(d-old['scores'][:,k,3].astype(float)*100).max(),np.mean(g[:,0]>.90)]
 geometry.append(geo);print('geometry',geo)
 u=(d-f+e-q)*.5;v=(d-e+f-q)*.5
 assert np.allclose(u+v,d-q,rtol=0,atol=1e-10)
 for name,t in [('energy_share',u),('remainder_share',v),('D_minus_perm',d-perm),('D',d-q),('D_minus_E',d-e)]:
  r=[k+1,name,*ci(t,y)];rows.append(r);print(name,np.round(r[2:5],5))
table(A/'parts.csv',rows);table(A/'geometry.csv',geometry)
