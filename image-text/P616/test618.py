from audit import *
ids=[];stats=[];aps=[];strength=[]
for k in range(2):
 z=np.load(A/f'ab618{k}.npz');b=np.load(A/f'ab617{k}.npz');a=np.load(A/f'ab616{k}.npz');assert np.array_equal(z['ids'],b['ids']) and np.array_equal(a['ids'],z['ids']);ids.extend(z['ids']);v=z['v'].astype('f8')*100
 err=np.abs(v[..., [0,3]]-100*b['v'][..., [0,1]]);print('drift',err.mean(),err.max(),'ortho',z['err']);assert err.mean()<.01 and z['err']<1e-7
 aps.append(v);stats.append(z['stats'].reshape(-1,16,2,4));strength.append(a['stats'][...,0])
assert sorted(ids)==list(range(83));v=np.concatenate(aps);s=np.concatenate(stats);g=np.concatenate(strength);assert np.isfinite(s).all() and np.isfinite(v).all()
y=np.broadcast_to(np.array(ids)[:,None,None],g.shape);high=g>g[:,:,::-1];assert high.sum()==1328
rows=[['subset','test','delta','lo','hi','win','classes','gross_up','gross_down']]
for part,use in [('all',np.ones_like(high)),('high',high),('low',~high)]:
 x=v[use];z=s[use];print(part,'other AP',np.round(x[:,1].mean(0),3),'fraction energy',np.mean((z[:,1]/z[:,2])**2))
 for name,dx in [('margin',z[:,0]),('unique_all',x[:,0,1]-x[:,0,0]),('unique_other',x[:,1,1]-x[:,1,0]),('redundant_other',x[:,1,2]-x[:,1,0]),('whole_other',x[:,1,3]-x[:,1,0]),('vs_random_pos',x[:,1,1]-x[:,1,4]),('vs_random_neg',x[:,1,1]-x[:,1,5])]:
  item=[part,name,*ci(dx,y[use])];rows.append(item);print(part,name,np.round(item[2:5],5))
table(A/'results618.csv',rows)
