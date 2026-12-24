from receive_fixed import *
import numpy as np
modes=lock['modes'];m=3

def dataset(s):
 if s=='sketchy_1':
  root=D.parents[1]/'P115'; files=sorted((root/'segments').glob('*/*.npz'));assert len(files)==142
  out=[]
  for path in files:
   h=read(path.with_suffix('.json'));assert sha(path.read_bytes())==h['sha']
   idx=[h['modes'].index(a) for a in modes]
   pr=[h['pairs'].index([idx[m],idx[i]]) for i in [0,1,2,4]]
   with np.load(path) as z:out.append((z['class_ids'],z['ap_all'][:,idx],z['p100'][:,idx],z['pair_changes'][:,pr],z['hits200'][:,idx]))
  u=tuple(np.concatenate(k) for k in zip(*out));assert u[0].size==14179
  return u
 root=D/s; cfg=lock['inventory']['splits'][s];a=read(root/'audit.json');h=read(root/'summary.json');b=(root/'paired.npz').read_bytes()
 assert a['rejected_two'] and all(r['passed'] for r in a['modes'].values())
 assert h['paired_sha256']==sha(b) and h['worker']['photos']==cfg['photo'][0] and h['worker']['checkpoint']==lock['inventory']['ck']
 assert h['worker']['modes']==modes
 assert all(lock['files']['image/'+k]==v for k,v in h['code_sha256'].items())
 assert h['startup_guard']['checks']==[13]*4
 with np.load(io.BytesIO(b)) as z:
  assert z['modes'].tolist()==modes and z['classes'].tolist()==cfg['classes']
  assert [len(z['sketches']),sha(chr(10).join(z['sketches']).encode())]==cfg['sketch']
  assert set(z['class_ids'])==set(range(len(z['classes'])))
  assert [z['classes'][i] for i in z['class_ids']]==[k.split('/')[1] for k in z['sketches']]
  np.testing.assert_allclose(z['hits200'],200*z['p200'],atol=2e-5)
  pr=[z['pairs'].tolist().index([m,i]) for i in [0,1,2,4]]
  return z['class_ids'],z['ap200' if s=='sketchy_2' else 'ap_all'],z['p200' if s=='sketchy_2' else 'p100'],z['pair_changes'][:,pr],z['hits200']

def assess(s):
 labels,ap,prec,c,hits=dataset(s)
 n=len(labels);k=int(labels.max()+1);count=np.bincount(labels)
 assert k=={'sketchy_1':25,'sketchy_2':21,'tuberlin':30}[s] and count.min()>0
 assert np.isfinite(ap).all() and np.isfinite(prec).all() and (c>=0).all()
 draw=np.random.default_rng(42).multinomial(k,[1/k]*k,size=10000)
 def ci(v):
  v=np.asarray(v,dtype=float)*100
  t=np.bincount(labels,weights=v);z=(draw@t)/(draw@count)
  return dict(mean=v.mean(),ci=np.percentile(z,[2.5,97.5]).tolist(),up=int(sum(t>0)),down=int(sum(t<0)))
 res={'n':n,'k':k,'map':{},'precision':{},'diff':{}}
 for i,key in enumerate(modes):
  res['map'][key]=ci(ap[:,i]);res['precision'][key]=ci(prec[:,i])
 for j,i in enumerate([0,1,2,4]):
  np.testing.assert_array_equal(hits[:,m]-hits[:,i],c[:,j,4]-c[:,j,5]);t=c[:,j].sum(0)
  res['diff'][modes[i]]=dict(**ci(ap[:,m].astype(float)-ap[:,i]),pairs=t[[0,1,4,5]].tolist())
 print(s,n,k,[(name,round(res['map'][name]['mean'],4),round(res['precision'][name]['mean'],4)) for name in modes],res['diff'])
 return res
if __name__=='__main__':
 result={s:assess(s) for s in ('sketchy_1',*keys)}
 for name in modes:
  x=[r['map'][name]['mean'] for r in result.values()];print(name,sum(x[:2])/2,sum(x)/3)
 (D/'result.json').write_text(json.dumps(result,indent=2))
