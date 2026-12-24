from fetch import *
import csv,numpy as np
files=[];modes=['CLIP','FP','AR','NP','Qfix','Pfix']
for i in range(2):
 m=rd(D/f'done{i}.json');f=D/f'obs{i}.npz';assert sha(f.read_bytes())==m['sha'] and m['err']<1e-6 and m['n']==7090-i and m['modes']==modes
 files.append(dict(np.load(f,allow_pickle=False)))
a,b=files;g=a['g'];cnt=a['counts'];n=len(g);assert n==17100 and np.array_equal(g,b['g']) and np.array_equal(cnt,b['counts']) and cnt.sum()==14179
G,U,B,src=[a[k]+b[k] for k in ('G','U','B','src')];assert np.all(cnt[g]>src) and src.sum()==14179
ap=100*(G[2]/np.bincount(g)[g]).sum(1)/cnt.sum();met={v['mode']:v for v in csv.DictReader((D.parent/'P109/metrics.csv').open())};np.testing.assert_allclose(ap,[float(met[m]['mAP']) for m in modes],atol=1.e-5,rtol=0)
np.testing.assert_allclose(G[1].sum(1)/cnt.sum(),[float(met[m]['hits']) for m in modes],atol=1.e-6,rtol=0)
S=np.vstack([np.ones(25),1-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def ci(v):return dict(mean=v[0],ci=np.percentile(v[26:],[2.5,97.5]).tolist(),loo=[min(v[1:26]),max(v[1:26])])
res={};tests={}
for sub,good in [('all',G/cnt[g]),('exclude',(G-U)/(cnt[g]-src))]:
 for h,col in enumerate(['score','hits','credit']):
  v={};data={}
  for i,j in [(5,3),(4,3),(1,3),(2,0)]:
   x=good[h,i]-good[h,j];y=B[h,i]-B[h,j];rr=np.array([np.corrcoef(x[g==k],y[g==k])[0,1] for k in range(25)])
   assert np.isfinite(rr).all();v[modes[i]]=rr
  v['difference']=v['Pfix']-v['Qfix']
  key=sub+'_'+col;res[key]={k:dict(**ci(S@r/S.sum(1)),classes=r.tolist()) for k,r in v.items()}
  if h<2:tests[key]=bool(min(res[key][k]['ci'][0] for k in ['Pfix','difference'])>0)
  print(key,[(k,round(q['mean'],4),np.round(q['ci'],4)) for k,q in res[key].items()])
print('ap',ap,'tests',tests);f=D/'decision.json';buf=json.dumps(dict(results=res,gates=tests,passed=all(tests.values())),indent=2).encode();assert not f.exists() or f.read_bytes()==buf;f.write_bytes(buf)
