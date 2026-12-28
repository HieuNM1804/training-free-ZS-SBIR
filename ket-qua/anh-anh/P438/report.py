from audit import *
rows=[['split','policy','group','n','dd','new','gain','lo','hi','perfect_gain','perfect_total']]
for k in range(2):
 z=np.load(A/f'{k}.npz');b=np.load(A.parent/f'P437/{k}.npz');t=np.load(A.parent/f'P437/ties{k}.npz');r=z['r'];y=b['y'];w=z['w'];a=b['near'];o=z['other'];s=b['scores'][:,k,:2].astype(float)*100;d=s[:,1]-s[:,0];known=w>=0
 assert np.array_equal(r[:,0],t['r'][:,:,:2]) and np.array_equal(w,b['w']) and np.array_equal(y,z['y'])
 assert np.array_equal(o[known],np.where(a[a[w]]==w,a[w],w)[known]) and (r[~known]==0).all()
 for j,name in enumerate(['optimistic','pessimistic','stable_id']):
  h=(r[:,:,j,:]>0)&(r[:,:,j,:]<=32);dd,now=h[:,0,:].T;old_any,new_any=h.any(1).T;new=~dd&now
  groups={'absent':~known,'stay':dd&now,'leave':dd&~now,'miss':known&~dd&~now,'already':new&old_any,'novel':new&~old_any}
  assert np.all(sum(v.astype(int) for v in groups.values())==1)
  assert abs(sum((d*v).mean() for v in groups.values())-d.mean())<1e-10
  groups.update(all_enter=new,pair_enter=~old_any&new_any,pair_leave=old_any&~new_any,all_rows=np.ones_like(new))
  for tag,v in groups.items():
   gain=((100-s[:,0])*v).mean();obs=s[v].mean(0) if v.any() else (np.nan,np.nan)
   line=[k+1,name,tag,int(v.sum()),*obs,*ci(d*v,y)[:3],gain,gain+s[:,0].mean()];rows.append(line)
   if j==2 or tag in ('all_enter','already','novel','pair_enter'):print(*line[:4],np.round(line[4:],5))
table(A/'entry.csv',rows)
