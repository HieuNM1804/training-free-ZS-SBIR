from pathlib import Path
import numpy as np,hashlib,json,csv
exec(Path('report.py').read_text().split('for k in range(2):')[0]);out[0]+=['clusters','new_false','lost_false']
for k in (0,1):
 d=np.load(f'p853{k}.npz');first=np.load(f'p852{k}.npz');ref=np.load(f'../P805/p807{k}.npz');sel=~np.isin(ref['idx'],first['idx']);a=d['ap'].astype(float)*100;y=d['y'];p=d['prob'];t=d['top'];c=d['classes'].tolist();pc=d['pc'];print('check',k,len(y),d['checks'],np.max(abs(d['ap'][:,0]-ref['ap'][sel,0])))
 assert str(d['code'])==hashlib.sha256(Path('p853.py').read_bytes()).hexdigest() and all(np.array_equal(d[j],ref[j][sel])for j in ('idx','grp','y'))
 audit=np.load(f'p854{k}.npz')
 assert all(np.array_equal(audit[j],d[j])for j in ('idx','grp','y'))
 for col_id in (0,2):
  assert np.array_equal(audit['ap'][:,col_id],ref['ap'][sel,0]) and np.array_equal(audit['ap'][:,col_id+1],d['ap'][:,0])
 assert all(np.array_equal(d[j][:,0],ref[j][sel,0]) for j in ('top','hits'))
 for j,name in enumerate(json.loads(Path('words.json').read_text())):
  if name not in c:continue
  target=c.index(name);m=y==target;wid=d['words'][j];src=d['grp'][m];assert np.all(first['y'][src]==target)
  for h,side in enumerate(['q','p']):
   b=1+8*j+4*h
   for r,col in enumerate(['type','type_part','repeat','repeat_part']):
    z=b+r;delta=a[:,z]-a[:,0];count=pc[target,j,z];false=t[~m,0]==wid;now=t[~m,z]==wid;row=[k+1,name,side,col,len(src),a[m,0].mean(),a[m,z].mean(),*ci(delta[m],src),*(int((t[m,i]==wid).sum())for i in (0,z)),*(p[m,i,j].mean() for i in (0,z)),count,pc[:,j,z].sum()-count,delta[~m].mean(),*ci(delta,y),len(np.unique(src)),int((~false&now).sum()),int((false&~now).sum())];out.append(row)
    if h==0:print(name,col,np.round(row[4:12],3),np.round(row[16:],3))
   g,x,n,v=a[m,b:b+4].T
   for term,vec in [('repeat_part-v-type_part',v-x),('part_given_repeat',v-n),('interaction',v-x-n+g)]:fx.append([k+1,name,side,term,*ci(vec,src)])
for name,data in [('results853',out),('effects853',fx)]:
 with open(name+'.csv','w',newline='')as f:csv.writer(f).writerows(data)
