from audit import *
rows=[['split','scope','arm','n','classes','rescues','missing_pair_only','missing_control_only','delta_pp','lo','hi','coverage','gram_error']]
for k in range(2):
 z=np.load(A/f'{k}.npz');p=np.load(A.parent/f'P472/{k}.npz');assert all(np.array_equal(z[a],p[a]) for a in ['y','w','idx']); assert z['err'].max()<3e-5
 y=z['y'];idx=np.arange(len(y));r=p['r'][idx,y];ok=z['w'][y]>=0;deep=ok&(r[:,0]>512);target=deep&(r[:,1]>32);counts=z['count'][idx,:,y];print('check',counts.shape,abs(counts[:,0].astype(int)-r[:,5]).max());assert np.array_equal(counts[:,0],r[:,5]);hits=counts>0
 for scope,mask in [('primary',target),('deep',deep),('miss32',ok&(r[:,0]>32)&(r[:,1]>32))]:
  for j,arm in enumerate(('pair','mirror','rotate','rotate32')):
   h=hits[mask];c=(h[:,0].astype(float)-h[:,j])*100;row=[k+1,scope,arm,len(h),len(set(y[mask])),h[:,j].sum(),(c>0).sum(),(c<0).sum(),*ci(c,y[mask])[:3],z['coverage'][mask,j].mean(),z['err'][j].max()]; rows.append(row);print(*row[:8],np.round(row[8:-1],3),row[-1])
table(A/'results.csv',rows)
