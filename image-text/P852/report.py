from pathlib import Path
import numpy as np,json,hashlib,csv
out=[['split','name','side','phrase','n','base_ap','ap','gain','lo','hi','top1_before','top1_after','prob_before','prob_after','photo_correct','photo_wrong','other_delta','map_delta','map_low','map_high']];fx=[['split','name','side','effect','gain','lo','hi']]
def ci(z,g):
 _,f=np.unique(g,return_inverse=True);u=np.bincount(f,weights=z);d=np.bincount(f);ix=np.random.default_rng(42).integers(len(u),size=(10000,len(u)));return [z.mean(),*np.percentile(u[ix].sum(1)/d[ix].sum(1),[2.5,97.5])]
for k in range(2):
 d=np.load(f'p852{k}.npz');ref=np.load(f'../P805/p806{k}.npz');a=d['ap'].astype(float)*100;y=d['y'];p=d['prob'];t=d['top'];c=d['classes'].tolist();pc=d['pc'];print('checks',d['checks'],np.max(abs(a[:,0]-ref['ap'][:,0]*100.)))
 assert str(d['code'])==hashlib.sha256(Path('p852.py').read_bytes()).hexdigest() and np.array_equal(d['idx'],ref['idx']) and np.array_equal(y,ref['y']) and np.allclose(a[:,0],100.*ref['ap'][:,0],rtol=0,atol=.00001)
 for j,name in enumerate(json.loads(Path('words.json').read_text())):
  if name not in c:continue
  target=c.index(name);m=y==target;wid=d['words'][j];ids=d['idx'][m];src=np.arange(len(ids));assert len(np.unique(ids))==len(src)
  for h,side in enumerate(['q','p']):
   b=1+8*j+4*h
   for r,col in enumerate(['type','type_part','repeat','repeat_part']):
    z=b+r;delta=a[:,z]-a[:,0];count=pc[target,j,z];row=[k+1,name,side,col,len(src),a[m,0].mean(),a[m,z].mean(),*ci(delta[m],src),*(int((t[m,i]==wid).sum())for i in (0,z)),*(p[m,i,j].mean() for i in (0,z)),count,pc[:,j,z].sum()-count,delta[~m].mean(),*ci(delta,y)];out.append(row);print(name,side,col,np.round(row[5:12],3),round(row[17],3))
   g,x,n,v=a[m,b:b+4].T
   for term,vec in [('repeat_part-v-type_part',v-x),('part_given_repeat',v-n),('interaction',v-x-n+g)]:fx.append([k+1,name,side,term,*ci(vec,src)])
for name,data in [('results',out),('effects',fx)]:
 with open(name+'.csv','w',newline='')as f:csv.writer(f).writerows(data)
