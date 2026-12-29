from audit import *
r=[['split','subset','metric','n','text','direct','delta','lo','hi','wins','classes']]
for k in (0,1):
 z=np.load(f'p736{k}.npz');o=np.load(f'p734{k}.npz');p=np.load(f'../P376/{k}.npz');ids=np.r_[z['idx'],z['extra']];y=z['y'];v=z['v'].astype('f8');assert all(np.array_equal(z[x],o[x])for x in ('idx','extra','model','gallery','psha','qsha','y')); assert np.isfinite(v).all() and np.array_equal(y,p['y'][ids]);print('replay',abs(v[:,:,9]-o['scores'][:,2,:2]).mean(),abs(v[:,:,9]-o['scores'][:,2,:2]).max()); assert abs(v[:,:,9]-o['scores'][:,2,:2]).mean()<1e-4
 m=p['scores'][ids,:2][:,:,[0,1,3]].max((1,2))<.5;pilot=np.arange(len(y))<len(z['idx']);assert m.sum()==[345,377][k];v[:,:,:3]*=100;v[:,:,4:]*=100
 for label,g in [('all',y>=0),('other3',m),('pilot',m&pilot),('repeat',m&~pilot),('rest',~m)]:
  for j,metric in enumerate(['pair','pair_minus_null','largest','distinct','winner','second','winner_minus_bg','term1_mass','term2_mass','P200','first_minus_second']):
   a,b=(v[g,:,j] if j<10 else v[g,:,7]-v[g,:,8]).T;row=[k+1,label,metric,int(g.sum()),a.mean(),b.mean(),*ci(a-b,y[g])[:5]];r.append(row)
   if label=='other3' or (label in ['all','repeat'] and j in (0,7)):print(*row[:4],np.round(row[4:9],3))
table(A/'concentration736.csv',r)
