from pathlib import Path
import hashlib,numpy as np,json,csv
exec(Path('../P852/report.py').read_text().split('for k in range(2):')[0]);out[0]=['scope',*out[0],'sources','base_map','new_map','own_same','other_same','other_changed']
check=[]
for k in (0,1):
 d=np.load(f'p857{k}.npz');assert str(d['code'])==hashlib.sha256(Path('p857.py').read_bytes()).hexdigest();idx=d['idx'];assert np.array_equal(idx,np.arange([14179,12694][k]));assert d['checks'].max()<.00005
 src,y,t,p,pc,classes=d['grp'],d['y'],d['top'],d['prob'],d['pc'],d['classes'].tolist();a=100*d['ap'].astype(float);ref=np.load(f'../P376/{k}.npz');assert np.array_equal(ref['y'],y);assert len(np.unique(src))==100*len(classes)
 for path,n in [('../P852/',852),('../P852/',853),('../P856/',856)]:
  q=np.load(f'{path}p{n}{k}.npz');ids=q['idx'];assert np.array_equal(q['y'],y[ids]);assert np.array_equal(q['words'],d['words']);cols=[0,1,5,9,13,17,21];prev=[0,2,6,12,16,20,24]
  for new,old in zip(cols,prev):
   err=a[ids,new]-q['ap'][:,old].astype(float)*100;check.append([k+1,n,new,old,len(ids),int(np.count_nonzero(err)),abs(err).max(),err.mean()]);assert abs(err).max()<.05 and abs(err.mean())<.0001
  if n==856:otherids=ids
 assert not len(np.intersect1d(src[otherids],src[np.setdiff1d(idx,otherids)]))
 for scope,h in [('complement',np.isin(idx,otherids)),('full',idx>=0)]:
  for j,name in enumerate(json.loads(Path('words.json').read_text())):
   if name not in classes:continue
   target=classes.index(name);m=h&(y==target);other=h&~m;wid=d['words'][j]
   for side,b in [('q',1+8*j),('p',5+8*j)]:
    for r,phrase in enumerate(['anchor','action','part','category']):
     z=b+r;delta=a[:,z]-a[:,0];count=pc[target,j,z];same=t[:,z]==t[:,0]
     row=[scope,k+1,name,side,phrase,int(m.sum()),a[m,0].mean(),a[m,z].mean(),*ci(delta[m],src[m]),*(int((t[m,i]==wid).sum())for i in (0,z)),*(p[m,i,j].mean()for i in (0,z)),count,pc[:,j,z].sum()-count,delta[other].mean(),*ci(delta[h],y[h]),len(np.unique(src[m])),a[h,0].mean(),a[h,z].mean(),delta[m&same].sum()/m.sum(),delta[other&same].sum()/other.sum(),delta[other&~same].sum()/other.sum()];out.append(row)
     if phrase==('type_part' if name=='parrot' else 'repeat_part') or (scope=='full' and side=='q'):print(*row[:5],np.round(row[5:13],3),np.round(row[17:24],3))
with open('results.csv','w',newline='') as f:csv.writer(f).writerows(out)

with open('replay.csv','w',newline='')as f:csv.writer(f).writerows(check)
