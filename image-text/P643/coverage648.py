from audit import *
rows=[['split','eps','match','weight','coverage','nq','metric','pos','neg','delta','lo','hi','n_positive','eligible_classes','valid_replicates','status']]
for k in (0,1):
 z=np.load(A/f'd648{k}.npz');o=np.load(A.parent/'P630'/f'd630{k}.npz');y=z['y'];assert np.array_equal(y,o['y']) and np.array_equal(z['idx'],o['idx'])
 v=z['v'];r=abs(z['ap']-o['scores'][:,0,0]);print('AP replay max',r.max(),'mean',r.mean(),'interpolation',max(z['err']));assert r.max()<2e-5 and max(z['err'])<1e-9 and np.isfinite(v).all()
 old=np.load(A/f'd647{k}.npz');print('raw AP max',abs(old['ap']-o['scores'][:,0,0]).max(),'nohit',sum(z['ap']==0));assert np.allclose(v[:,1,0],np.where(z['ap']>0,1-z['ap'],0),atol=1.e-6)
 _,j=np.unique(y,return_inverse=True);nc=j.max()+1;b=np.random.default_rng(42).integers(nc,size=(10000,nc))
 for h,s in enumerate(v.transpose(1,0,2)):
  n=s[:,1];mass=np.bincount(j,n);den=mass[b].sum(1);valid=den>0;print(k+1,h,'eligible classes, valid draws and matched weight',int((mass>0).sum()),valid.sum(),n.sum())
  for i,name in enumerate(['logDD','log_max','log_concentration','photo_only','sketch_only','photo_minus_sketch','breakpoint','neither']):
   p,q=s[:,i+2],s[:,i+10];d=np.bincount(j,p-q);u=d[b].sum(1)[valid]/den[valid]
   row=[k+1,[1.01,1.05][h//2],'peak_and_concentration',['flat','loss'][h%2],n.sum()/s[:,0].sum(),int((n>0).sum()),name,p.sum()/n.sum(),q.sum()/n.sum(),d.sum()/n.sum(),*np.percentile(u,[2.5,97.5]),int((d>0).sum()),int((mass>0).sum()),int(valid.sum()),'eligible' if valid.mean()>.99 else 'insufficient']
   if valid.mean()<=.99:row[10:12]=[np.nan,np.nan]
   rows.append(row)
   if i in (3,5,6) and k==1:print(k+1,h,name,np.round([row[4],*row[7:12]],6))
table(A/'results648.csv',rows)
