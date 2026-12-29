from audit import *
z=[]
for i,h in enumerate(['efc5b8009b1a4b86451eadfefb5700303cb62bf7e6495c054b47f893f51da239','1440ee4f8fc909feebbd7ae03928bcb09510e5a002f62013de181c64805217e8']):
 p=A/f'p664{i}.npz';assert sha(p)==h;z.append(np.load(p))
a,b=z;assert all(np.array_equal(a[f],b[f]) for f in ['keys','cls','names','spl','n']);y=a['cls'];key=a['keys'];fold,orig=a['spl'].T;names=a['names'];H=np.array([v['v'] for v in z])*100
assert np.isfinite(H).all() and len(names)==4
for k in range(2):
 t=fold==k;o=np.load(A.parent/'P643'/f'd652{k}.npz');v=o['v'][orig[t]][:,[0,5]][:,:,[0,3]].transpose(1,0,2)*100
 assert np.all(np.bincount(y[t])==40) and len(set(key[t]))==160
 err=abs(H[k][:,t]-v);print('replay pp',err.max(),err.mean());assert err.max()<.002
common=set(key[fold==0])&set(key[fold==1]);print('positives',a['n'],'overlap',len(common));keep=~np.isin(key,list(common))
for h in common:assert np.max(abs(np.diff(H[:,:,key==h,:],axis=2)))<.002
rows=[['sample','class','n','ext1_all','ext1_200','ext2_all','ext2_200','gallery_all','gallery_200','metric1','metric2','interaction']];ests=[['sample','metric','estimate','lo','hi','wins']]
d=H[:,1]-H[:,0];r,s,t,u=d[0,:,0],d[0,:,1],d[1,:,0],d[1,:,1];mat=np.stack([r,s,t,u,t-r,u-s,s-r,u-t,u-s-t+r],1)
for tag,ix in [('first',fold==0),('second',fold==1),('second_only',(fold==1)&keep),('without_overlap',keep),('unique',(fold==0)|keep)]:
 for i,n in enumerate([*names,'mean']):
  j=ix&(y==i) if i<4 else ix;v=mat[j].mean(0);rows.append([tag,n,int(j.sum()),*v]);
  if tag in ('first','second') or i==4:print(tag,n,j.sum(),np.round(v,3))
 for col,n in enumerate(rows[0][3:]):ests.append([tag,n,*ci(mat[ix,col],y[ix])[:4]])
table(A/'results664.csv',rows);table(A/'contrasts664.csv',ests)
