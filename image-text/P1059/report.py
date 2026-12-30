from pathlib import Path
import hashlib,json,io,sys,zipfile,csv
import numpy as np
sha=lambda x:hashlib.sha256(x).hexdigest()
rows=[];checks=[];classes=[];diffs=[];drift=[]
for i,n in [(1,14179),(2,12694)]:
 p=Path(f'fp1059a-{i}.zip');z=zipfile.ZipFile(p);assert z.testzip() is None
 get=lambda f:z.read(f'split{i}/'+f);md=lambda f:json.loads(get(f+'.json'))
 d=md('done');q=md('check');g=md('proof/result');b=md('index');r=b['ready']
 assert d['n']==n and g['passed'] and q['config']==d['config']==sha(Path('image/lock92.json').read_bytes())
 a=get(f'{n}.npz');assert sha(a)==md(str(n))['sha'];data=dict(np.load(io.BytesIO(a)))
 names=data['modes'].tolist();y=data['label'];M=data['metrics'].astype(float)*100;k=(i-1)*2
 assert names==r['modes'] and M.shape==(n,5,4) and np.isfinite(M).all() and np.array_equal(data['index'],np.arange(n))
 prior=Path(f'../../visual-2/V114/full1/split{i}')
 f=prior/f'{n}.npz';assert sha(f.read_bytes())==json.loads(f.with_suffix('.json').read_bytes())['sha']
 assert b['rgb']==json.loads((prior/'index.json').read_bytes())['rgb']
 assert q['ids_sha']==json.loads((prior/'check.json').read_bytes())['ids_sha']
 ref=np.load(f,allow_pickle=False);np.testing.assert_array_equal(y,ref['label']);np.testing.assert_array_equal(data['index'],ref['index'])
 assert names==['CLIP','FP','NP','FAR','AR']
 assert r['checkpoint']=='b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836'
 c=len(q['names']);counts=np.bincount(y);W=np.random.default_rng(42).multinomial(c,[1/c]*c,10000)
 def ci(x):
  a=np.bincount(y,weights=x);lo,hi=np.quantile((W@a)/(W@counts),[.025,.975]);return [x.mean(),lo,hi,int(sum(a>0))]
 print(i,n,q['nphoto'],g,flush=True)
 for refname in ['CLIP','FP']:
  vs=ref['metrics'][:,ref['modes'].tolist().index(refname),k].astype(float)*100
  diffs.append([i,refname,'B32-'+refname,*ci(M[:,names.index(refname),k]-vs)])
 b16=Path('../P1058')
 prev=next(t for t in csv.DictReader((b16/'checks.csv').open()) if int(t['split'])==i)
 archive=b16/f'fp1058a-{i}.zip'
 assert sha(archive.read_bytes())==prev['sha']
 with zipfile.ZipFile(archive) as orig:
  assert orig.testzip() is None
  old=lambda p:orig.read(f'split{i}/'+p)
  assert json.loads(old('check.json'))['ids_sha']==q['ids_sha']
  assert json.loads(old('index.json'))['rgb']==b['rgb']
  raw=old(f'{n}.npz');assert sha(raw)==json.loads(old(f'{n}.json'))['sha']
  with np.load(io.BytesIO(raw),allow_pickle=False) as npz:
   for field in ['index','label','modes']:np.testing.assert_array_equal(data[field],npz[field])
   B=npz['metrics'].astype(float)*100
 assert M.shape==B.shape and np.isfinite(B).all()
 for j,name in enumerate(names):diffs.append([i,name,'B16-'+name,*ci(M[:,j,k]-B[:,j,k])])
 for u,v in [(1,2),(1,0),(2,0),(3,4)]:
  tag=names[u]+'-'+names[v]
  diffs.append([i,tag,'B16-'+tag,*ci((M[:,u,k]-M[:,v,k])-(B[:,u,k]-B[:,v,k]))])
 for j,name in enumerate(names):
  row=[i,name,*M[:,j].mean(0),*ci(M[:,j,k])[1:3]];rows.append(row);print(name,np.round(row[2:],3))
  for l in range(j):
   a1,b1=(l,j) if (l,j) in ((1,2),(3,4)) else (j,l)
   diffs.append([i,names[a1],names[b1],*ci(M[:,a1,k]-M[:,b1,k])])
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
