from audit import *
# With genuinely equivalent labels the group collision formula must hold exactly.
r=np.random.default_rng(42);E=np.eye(13)[r.integers(13,size=70)];H=E@E.T
q=r.dirichlet(np.ones(70),40);p=r.dirichlet(np.ones(70),33)
err=np.max(abs((q@H)@p.T-(q@E)@(p@E).T));assert err<1e-12;print('exact groups',err)
rows=[['ext','class','word','nearest','weight','degree','name_ap','neighbor_ap','same_best','neighbor_best']]
for k in range(2):
 z=np.load(A/f'{k}.npz');ap=np.load(A.parent/f'P302/{k}.npz')['ap'].mean(0);w=np.load(A.parent/f'P301/{k}.npz')['w'];g=z['gain'];print('mass',np.quantile(g[:,:2],[.05,.5,.95],axis=0),'errors',g[:,2:].max(0));print('degree',np.quantile(z['deg'],[0,.25,.5,.75,1]));print('max strength',np.quantile(z['strength'],[.05,.5,.95]));assert (g[:,2]<1.e-4).all() and (g[:,3]<.01).all() and (z['near']!=np.arange(len(z['near']))).all()
 for c,i in enumerate(w):
  if i<0: continue
  j=z['near'][i];rows.append([k+1,c,i,j,z['strength'][i],z['deg'][i],100*ap[i,c],100*ap[j,c],int(ap[i].argmax()==c),int(ap[j].argmax()==c)])
 tab=np.asarray([t for t in rows[1:]if t[0]==k+1]);print('classes',k+1,len(tab),'AP',tab[:,6:8].mean(0),'best',tab[:,8:].sum(0))
table(A/'neighbors.csv',rows)
