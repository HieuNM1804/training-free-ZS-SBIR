from audit import *
rows=[['split','input','n','zeros','p_min','condition_number','max_L2','median_L2','max_L2_64','weak_share_pct','weak_image_energy_pct']];out=[['split','method','AP','delta','lo','hi','mean_abs_AP','max_abs_AP']]
for k in [0,1]:
 p=np.load(A/f'd643{k}.npz');z=np.load(A/f'd645v{k}.npz');old=np.load(A.parent/'P630'/f'd630{k}.npz');n=int(z['N']);v=z['err'];l=p['e'];assert np.isfinite(v).all() and int(p['N'])==n and l.min()>0 and np.allclose(z['L'],l,atol=1e-10)
 assert np.array_equal(old['idx'],z['idx']) and np.array_equal(old['y'],z['y']) and max(z['checks'])<2e-5
 for j,name in [(slice(0,n),'gallery'),(slice(n,None),'sketch')]:
  r=p['v'][j];s=v[j];diff=np.max(abs(np.sqrt(s[:,0])-r[:,2]));print('replay max L2 drift',diff);assert diff<1e-6
  a=[k+1,name,len(s),int(r[:,0].sum()),r[:,1].min(),np.sqrt(l[-1]/l[0]),r[:,2].max(),np.median(r[:,2]),np.sqrt(s[:,2].max()),100*s[:,1].sum()/s[:,0].sum(),100*s[:,3].mean()];rows.append(a);print(a[:3],np.array(a[3:]))
 x=z['v'][:,0,:].astype(float)*100
 for i,name in enumerate(['image','inverse32','inverse64']):
  d=x[:,i]-x[:,0];row=[k+1,name,x[:,i].mean(),*ci(d,z['y'])[:3],abs(d).mean(),abs(d).max()];out.append(row);print(name,np.array(row[2:]))
table(A/'results643.csv',rows);table(A/'results645.csv',out)
