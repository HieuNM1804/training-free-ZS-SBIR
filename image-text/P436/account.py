from audit import *
rows=[['split','condition','n','within','share','lo','hi','wins','classes','positive','negative']]
for k in (0,1):
 p=A.parent; m,y,x=read(p/f'P350/residual350a/{k}');j=m['indices'];z=np.load(A/f'{k}.npz');b=np.load(p/f'P376/{k}.npz');u=b['ranks'][j];s=z['scores'][:,k,:].astype(float)*100
 assert np.array_equal(b['y'][j],y) and np.array_equal(z['y'],y)
 hard=np.all(u>32,1); known=b['w'][j]>=0;assert np.array_equal(known,z['valid']);assert np.array_equal(hard,np.isin(j,np.load(p/f'P426/{k}.npz')['ix']))
 v=s[:,1]-s[:,0];assert np.max(abs(x[:,1,0]-s[:,0]))<.002
 for name,sel in [('miss32',hard),('other_known',known&~hard),('absent',~known)]:
  row=[k+1,name,int(sel.sum()),v[sel].mean(),*ci(sel*v,y)];rows.append(row);print(name,k,row[:7])
 assert abs(sum(t[4] for t in rows[-3:])-v.mean())<1.e-8
 print('offdiag_mass',np.quantile(z['gain'][:,0],[.05,.5,.95]),'identity',np.abs(s[:,0]-s[:,-1]).max())
table(A/'account.csv',rows)
