from pathlib import Path as P
import sys,hashlib,csv,json,zipfile,io,numpy as np
sha=lambda b:hashlib.sha256(b).hexdigest()
rows=[];eff=[];pair=[];proof=[];cls=[]
for i,n,N in [(1,300,14179),(2,252,12694)]:
 z=zipfile.ZipFile(f'{sys.argv[1]}-{i}.zip'); read=lambda p:z.read(f'split{i}/'+p); meta=lambda p:json.loads(read(p+'.json'))
 a=read(f'{n:05}.npz');assert sha(a)==meta(f'{n:05}')['sha'];a=dict(np.load(io.BytesIO(a)))
 d=meta('done');r=meta('index');b=meta('check');g=meta('proof/result');assert d['n']==n and g['passed']
 y=a['label'];idx=a['index'];M=a['metrics'].astype(float)*100; names=a['modes'].tolist();k=2*i-2
 assert np.isfinite(M).all() and (np.bincount(y)==12).all() and len(set(a['src']))==n
 def prior(v,tag,num):
  path=P('../../visual-2')/f'V{v}/{tag}/split{i}';p=path/f'{num:05}.npz';assert sha(p.read_bytes())==json.loads(p.with_suffix('.json').read_bytes())['sha']
  assert r['rgb']==json.loads((path/'index.json').read_bytes())['rgb']
  return np.load(p,allow_pickle=False)
 u=prior(114,'full1',N);v=prior(125,'pilot1',n)
 np.testing.assert_array_equal(u['metrics'][idx],a['metrics'][:,:25]);np.testing.assert_array_equal(v['index'],idx)
 np.testing.assert_array_equal(a['src'],v['src']);np.testing.assert_array_equal(v['metrics'][:,[0,1,17]],a['metrics'][:,[0,1,17]])
 np.testing.assert_array_equal(a['score_sha'],u['score_sha'][idx]);np.testing.assert_array_equal(a['pairs'].sum(1)[:,0,6:],u['bounds'][idx,4:6]);print('verified',i,n,g,r['ready']['numeric'])
 vv=v['metrics'].astype(float)*100;test={f'V125_{v["modes"][j]}':vv[:,j,k]for j in range(vv.shape[1])};test.update({names[j]:M[:,j,k] for j in range(25)})
 za=np.load(f'../P865/p865b{i-1}.npz');ca=np.load(f'../P1052/p1052{i-1}.npz')
 assert str(za['gallery'])==r['rgb']==str(ca['sha'])
 np.testing.assert_array_equal(za['y'][idx],y);np.testing.assert_array_equal(ca['y'][idx],y)
 test['Z']=100*za['ap'][idx,0].astype(float)
 old=100*ca['ap'][idx,0,23].astype(float)
 print('P376 AP replay mean absolute/max, pp',abs(M[:,25,k]-old).mean(),abs(M[:,25,k]-old).max())
 changed=M[:,28,k]-M[:,25,k];order=M[:,29,k]-M[:,30,k]
 best=max(test,key=lambda x:test[x].mean());print('strongest',best,test[best].mean());test.update({names[j]:M[:,j,k]for j in range(25,33) if j!=28})
 c=len(b['names']);W=np.random.default_rng(42).multinomial(c,[1/c]*c,10000)
 def ci(x):
  g=np.bincount(y,weights=x)/12;return [x.mean(),*np.quantile(W@g/c,[.025,.975]),(g>0).sum(),(g.sum()-g.max())/(c-1)]
 print('order - mass',ci(order),'interaction',ci(changed-M[:,29,k]-M[:,30,k]+2*M[:,25,k]))
 for j,name in enumerate(names):
  summary=[i,name,*M[:,j].mean(0),*ci(M[:,j,k])[1:]];rows.append(summary)
  if j in (0,1,17) or j>=25:print(name,np.round(summary[2:6],3))
 for name,x in test.items():
  diff=ci(M[:,28,k]-x);eff.append([i,name,int(name==best),*diff]);
  if name==best or name in names[25:] or name in ('FP','QprojSR','CLIP','Z'):print('vs',name,np.round(diff,4))
 for j,name in enumerate(names[25:]):
  for level,ix in [('all_except_source',slice(0,3)),('1-200',0),('201-1000',1),('over1000',2),('source',3)]:
   cnt=a['pairs'][:,ix,j].reshape(n,-1,8).sum(1)
   pair.append([i,name,level,*cnt.sum(0),*ci(cnt[:,0]-cnt[:,1])]);
   if j==3:print(level,cnt.sum(0))
  ref=a['top'][:,0];tar=a['top'][:,j+1];src=a['src']
  def enter(xx,yy,hits):return np.array([(~np.isin(x,y)&h&(x!=s)).sum() for x,y,h,s in zip(xx,yy,hits,src)])
  gained=enter(tar,ref,a['hits'][:,j+1]);lost=enter(ref,tar,a['hits'][:,0]);other=(a['source'][:,j+1,1]-a['source'][:,0,1])*100
  cls.append([i,name,gained.sum(),lost.sum(),*ci(other)])
  if j==3:print('top200 in/out',gained.sum(),lost.sum(),'non-source',ci(other))
 proof.append([i,n,g['passed'],g['exact_rank_metrics'],*r['ready']['numeric'],d['seconds'],r['ready']['peak'],a['dt'].mean()])
for name,table,fields in [('scores',rows,'method APall P100 AP200 P200 lo hi pos_classes loo_min'),('effects',eff,'reference strongest delta lo hi pos_classes loo_min'),('pairs',pair,'method depth fixed broken wrong_tied right_tied qsr_fixed qsr_broken common_wrong common_right net lo hi pos_classes loo_min'),('moves',cls,'method into200 out200 ap_all_other lo hi pos_classes loo_min'),('check',proof,'n guard exact norm_error seconds peak_bytes mean_query_seconds')]:
 with open(name+'.csv','w',newline='')as f:
  w=csv.writer(f);w.writerow(['split',*fields.split()]);w.writerows(table)
