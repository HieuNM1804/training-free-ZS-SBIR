from pathlib import Path
import hashlib,numpy as np,json,csv
exec(Path('../P852/report.py').read_text().split('for k in range(2):')[0]);out[0]=['scope',*out[0],'sources','base_map','new_map','own_same','other_same','other_changed']
for k in (0,1):
 ds=[np.load(f'{path}p{n}{k}.npz')for n,path in [(852,'../P852/'),(853,'../P852/'),(856,'')]]
 for j,(n,path) in enumerate([(852,'../P852/'),(853,'../P852/'),(856,'')]):
  d=ds[j];assert str(d['code'])==hashlib.sha256(Path(path+f'p{n}.py').read_bytes()).hexdigest();assert all(np.array_equal(d[x],ds[0][x]) for x in ['pc','classes','words','model']);assert d['checks'].max()<.00005
 N=len(ds[0]['y']);src=np.r_[np.arange(N),ds[1]['grp'],ds[2]['grp']+N];cat=lambda key:np.concatenate([d[key]for d in ds]);idx=cat('idx');y=cat('y');assert np.array_equal(np.sort(idx),np.arange([14179,12694][k]));assert np.array_equal(y,np.load(f'../P376/{k}.npz')['y'][idx]);assert all(len(set(y[src==g]))==1 for g in np.unique(src));a=100*cat('ap').astype(float);t=cat('top');p=cat('prob');classes=d['classes'].tolist();pc=d['pc'];print('split',k+1,'unique',len(idx),len(np.unique(src)),'baseline',a[:,0].mean(),flush=True)
 for scope,h in [('complement',src>=N),('full',src>=0)]:
  for j,name in enumerate(json.loads(Path('../P852/words.json').read_text())):
   if name not in classes:continue
   target=classes.index(name);m=h&(y==target);other=h&~m;wid=d['words'][j]
   for side,b in [('q',1+8*j),('p',5+8*j)]:
    for r,phrase in enumerate(['type','type_part','repeat','repeat_part']):
     z=b+r;delta=a[:,z]-a[:,0];count=pc[target,j,z];same=t[:,z]==t[:,0]
     row=[scope,k+1,name,side,phrase,int(m.sum()),a[m,0].mean(),a[m,z].mean(),*ci(delta[m],src[m]),*(int((t[m,i]==wid).sum())for i in (0,z)),*(p[m,i,j].mean()for i in (0,z)),count,pc[:,j,z].sum()-count,delta[other].mean(),*ci(delta[h],y[h]),len(np.unique(src[m])),a[h,0].mean(),a[h,z].mean(),delta[m&same].sum()/m.sum(),delta[other&same].sum()/other.sum(),delta[other&~same].sum()/other.sum()];out.append(row)
     if phrase==('type_part' if name=='parrot' else 'repeat_part') or (scope=='full' and side=='q'):print(*row[:5],np.round(row[5:13],3),np.round(row[17:24],3))
with open('results.csv','w',newline='') as f:csv.writer(f).writerows(out)
