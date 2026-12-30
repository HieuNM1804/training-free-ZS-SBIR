import csv,hashlib,io,json,tarfile,zipfile,sys
from pathlib import Path as P
import numpy as np
sha=lambda b:hashlib.sha256(b).hexdigest()
nets=['b32','b16','l14']
keys=['CLIP','FP','NP','FAR','AR'];fields=['APall','P100','AP200','P200']
metrics=[];comparisons=[];checks=[];ties=[];replication=[];signatures={};raw={}
with tarfile.open('tu1060a.tgz') as tf:
 locks={net:tf.extractfile(net+'/image/lock92.json').read() for net in nets}
 for net in nets:
  for f,h in json.loads(locks[net]).items():
   assert sha(tf.extractfile(net+'/image/'+f).read().replace(b'\r\n',b'\n'))==h
  for f in ['run.py','meta1.json','meta2.json','meta3.json']:
   assert tf.extractfile(net+'/image/'+f).read()==(P('image')/f).read_bytes()
for net in nets:
 for i,n,g,c,k in [(1,14179,17100,25,0),(2,12694,12552,21,2),(3,2130,27262,30,0)]:
  archived=(net!='b32' and i!=3)
  if archived:
   pid=1058 if net=='b16' else 1059
   d=P(f'../P{pid}');path=d/f'fp{pid}a-{i}.zip'
   assert sha(path.read_bytes())==next(r['sha'] for r in csv.DictReader((d/'checks.csv').open()) if int(r['split'])==i)
   lock=(d/'image/lock92.json').read_bytes()
   for f in ['experiments/one_sketch/worker.py','experiments/one_sketch/visual.py','tf_sbir/metrics.py','experiments/one_sketch/evaluate.py']:
    assert json.loads(locks[net])[f]==json.loads(lock)[f]
  else:
   path=P(f'tu1060a-{net}-{i}.zip');lock=locks[net]
  z=zipfile.ZipFile(path);assert z.testzip() is None
  read=lambda f:z.read(f'split{i}/'+f)
  js=lambda f:json.loads(read(f+'.json'))
  d,q,idx,gtest=map(js,['done','check','index','proof/result'])
  assert d['n']==q['nquery']==n and q['nphoto']==idx['ready']['photos']==g and len(q['names'])==c
  assert d['config']==q['config']==sha(lock) and gtest['passed']
  assert q['ids_sha']==json.loads(P(f'image/meta{i}.json').read_bytes())['ids_sha']
  stem=f'{n:05d}';data=read(stem+'.npz');assert sha(data)==js(stem)['sha']
  a=dict(np.load(io.BytesIO(data),allow_pickle=False)); y=a['label']; M=a['metrics'].astype(float)*100
  assert a['modes'].tolist()==keys==idx['ready']['modes'] and M.shape==(n,5,4)
  assert np.isfinite(M).all() and np.array_equal(a['index'],np.arange(n))
  np.testing.assert_allclose(M.mean(0),np.array(d['mean'])*100,atol=.001)
  ck=idx['ready']['checkpoint'];worker=P(net if net!='l14' else 'image/experiments/one_sketch')/'worker.py'
  assert len(ck)==64 and ck in worker.read_text()
  sig=[q['names'],q['ids_sha'],idx['rgb'],y.tolist()];assert signatures.setdefault(i,sig)==sig
  counts=np.bincount(y);assert len(counts)==c and min(counts)>0
  W=np.random.default_rng(42).multinomial(c,[1/c]*c,10000)
  def ci(x):
   a=np.bincount(y,weights=x);lo,hi=np.quantile((W@a)/(W@counts),[.025,.975]);return [x.mean(),lo,hi,int(sum(a>0))]
  for j,name in enumerate(keys):
   metrics.append([net,i,name,*M[:,j].mean(0),fields[k],*ci(M[:,j,k])[1:3]])
  for l,r in [(2,0),(1,0),(1,2),(2,4),(1,3),(3,4)]:
   for f in (0,2,1,3):comparisons.append([net,i,keys[l],keys[r],fields[f],*ci(M[:,l,f]-M[:,r,f]),c])
  err=[]
  for f in z.namelist():
   if not ('/proof/' in f and f.endswith('.json')):continue
   details=json.loads(z.read(f)).get('checks',{})
   if not isinstance(details,dict):continue
   for mode,item in details.items():
    err.append(item['max_abs']);assert item['passed']
    for order in ['native','aligned']:
     if not item[order]['exact']:ties.append([net,i,f,mode,order,item['max_abs'],str(item[order]['metrics_delta']),str(item[order]['topk'])])
  assert len(err)==45 and max(err)<=1e-6
  checks.append([net,i,n,g,len(err),max(err),gtest['exact_rank_metrics'],d['seconds'],idx['ready']['peak'],sha(path.read_bytes()),idx['rgb'],ck])
  print(net,i,'CLS NP FP',M[:,[0,2,1],k].mean(0).round(4))
  z.close()
  if net=='b32' and i!=3:
   prior=P(f'../../visual-2/V114/full1/split{i}')
   f=prior/f'{n}.npz';assert sha(f.read_bytes())==json.loads(f.with_suffix('.json').read_bytes())['sha']
   assert idx['rgb']==json.loads((prior/'index.json').read_bytes())['rgb']
   assert q['ids_sha']==json.loads((prior/'check.json').read_bytes())['ids_sha']
   with np.load(f,allow_pickle=False) as old:
    for name in ['index','label']:np.testing.assert_array_equal(a[name],old[name])
    for mode in ['CLIP','FP']:
     diff=M[:,keys.index(mode),k]-old['metrics'][:,old['modes'].tolist().index(mode),k].astype(float)*100
     replication.append([net,i,mode,diff.mean(),np.abs(diff).max(),np.count_nonzero(diff)])
for name,header,data in [('scores','model APall P100 AP200 P200 primary lo hi',metrics),('contrasts','model reference metric delta lo hi positive_classes classes',comparisons),('checks','queries photos checks max_error exact seconds peak_bytes sha photo_rgb_sha checkpoint',checks),('ties','file mode order max_abs delta topk',ties),('replication','mode delta max_abs differing_rows',replication)]:
 with open(name+'.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['backbone','split',*header.split()]);w.writerows(data)
