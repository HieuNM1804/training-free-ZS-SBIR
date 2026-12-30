from pathlib import Path
import hashlib,json,io,sys,zipfile,csv
import numpy as np
sha=lambda x:hashlib.sha256(x).hexdigest()
rows=[];checks=[];classes=[];diffs=[];drift=[]
for i,n in [(1,14179),(2,12694)]:
 p=Path(f'fp1057a-{i}.zip');z=zipfile.ZipFile(p);assert z.testzip() is None
 get=lambda f:z.read(f'split{i}/'+f);md=lambda f:json.loads(get(f+'.json'))
 d=md('done');q=md('check');g=md('proof/result');b=md('index');r=b['ready']
 assert d['n']==n and g['passed'] and q['config']==d['config']==sha(Path('image/lock92.json').read_bytes())
 a=get(f'{n}.npz');assert sha(a)==md(str(n))['sha'];data=dict(np.load(io.BytesIO(a)))
 names=data['modes'].tolist();y=data['label'];M=data['metrics'].astype(float)*100;k=(i-1)*2
 assert names==r['modes'] and M.shape==(n,5,4) and np.isfinite(M).all() and np.array_equal(data['index'],np.arange(n))
 prior=Path(f'../P1056/dn1056a-{i}.zip')
 old=zipfile.ZipFile(prior);priorname=f'split{i}/'
 assert b['rgb']==json.loads(old.read(priorname+'index.json'))['rgb']
 assert q['ids_sha']==json.loads(old.read(priorname+'check.json'))['ids_sha']
 f=old.read(priorname+str(n)+'.npz');assert sha(f)==json.loads(old.read(priorname+str(n)+'.json'))['sha']
 ref=np.load(io.BytesIO(f),allow_pickle=False);np.testing.assert_array_equal(y,ref['label'])
 assert names==['DINOv2-B14','FP','NP','FP-LS','NP-LS']
 j=ref['modes'].tolist().index(names[0]);np.testing.assert_array_equal(M[:,0],100*ref['metrics'][:,j].astype(float))
 c=len(q['names']);counts=np.bincount(y);W=np.random.default_rng(42).multinomial(c,[1/c]*c,10000)
 def ci(x):
  a=np.bincount(y,weights=x);lo,hi=np.quantile((W@a)/(W@counts),[.025,.975]);return [x.mean(),lo,hi,int(sum(a>0))]
 print(i,n,q['nphoto'],g,flush=True)
 for j,name in enumerate(names):
  row=[i,name,*M[:,j].mean(0),*ci(M[:,j,k])[1:3]];rows.append(row);print(name,np.round(row[2:],3))
  for l in range(j):diffs.append([i,name,names[l],*ci(M[:,j,k]-M[:,l,k])])
  for l,cl in enumerate(q['names']):classes.append([i,name,cl,counts[l],*M[y==l,j].mean(0)])
 assert b['ready']['photos']==q['nphoto']
 np.testing.assert_allclose(M.mean(0),np.array(d['mean'])*100,atol=.001)
 nchecks=0;maxerr=0.
 for f in z.namelist():
  if '/proof/' not in f or not f.endswith('.json'):continue
  checks0=json.loads(z.read(f)).get('checks',{})
  if not isinstance(checks0,dict):continue
  for name,item in checks0.items():
   nchecks+=1;maxerr=max(maxerr,item['max_abs']);assert item['passed']
   for order in ('native','aligned'):
    if not item[order]['exact']:drift.append([i,f,name,order,item['max_abs'],str(item[order]['metrics_delta']),str(item[order]['topk'])])
 assert nchecks==45 and maxerr<=1e-6,(nchecks,maxerr)
 checks.append([i,n,q['nphoto'],nchecks,maxerr,g['exact_rank_metrics'],d['seconds'],r['peak'],sha(p.read_bytes())])
for fn,cols,arr in [('scores','model APall P100 AP200 P200 primary_lo primary_hi',rows),('classes','model class n APall P100 AP200 P200',classes),('differences','model vs delta lo hi positive_classes',diffs),('checks','queries photos tests max_error exact seconds bytes sha',checks),('ties','file model order max_error metric_changes ranks',drift)]:
 with open(fn+'.csv','w',newline='')as f:
  w=csv.writer(f);w.writerow(['split',*cols.split()]);w.writerows(arr)
