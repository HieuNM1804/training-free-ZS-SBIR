from report import *
import time,datetime
for step in range(240):
 if (D/'decision.json').exists():break
 v=json.loads((D/'remote.jsonl').read_bytes().splitlines()[-1]); r=[j['rc'] for j in v['states']];lag=(datetime.datetime.now()-datetime.datetime.fromisoformat(v['at'])).total_seconds()
 if step%25==0:print(v['at'],r,[j['saved'][-1:] for j in v['states']],flush=True)
 if any(x not in [None,0] for x in r) or lag>360:print('check handles',r,lag);break
 time.sleep(12)
if not (D/'decision.json').exists():sys.exit(2)
meta,z=load();bs=Bootstrap(z['class_ids']);m=read(D/'decision.json');print('decision',m['gates']);print(m['domain'])
for j in [0,1]:
 v=read(D.parent/'P119/validation.json')['shards'][j]
 for idx,part in enumerate(sorted((D.parent/f'P119/segments/{j}').glob('*.npz'))):
  assert sha(part.read_bytes())==v['segments'][idx];t=read(part.with_suffix('.json'));sl=slice(2*t['start']+j,2*t['stop']+j,2)
  with np.load(part,allow_pickle=False) as q:
   for k in meta['fields']+['hits200']:np.testing.assert_array_equal(z[k][sl,:6],q[k][:,:6])
   np.testing.assert_array_equal(z['sketches'][sl],q['sketches'])
   np.testing.assert_array_equal(z['pair_changes'][sl,:5],q['pair_changes'][:,:5])
print('repeated controls passed');ap=100*z['ap_all'].astype(float);c={}
for k,row in m['comparisons'].items():
 a,b=[MODES.index(x) for x in k.split('-')];d=ap[:,a]-ap[:,b];lst=[]
 for j,label in enumerate(meta['classes']):
  idx=np.flatnonzero(bs.y==j);r=idx[np.argsort(d[idx],kind='stable')];lst.append(dict(name=label,delta=d[idx].mean(),extrema=[dict(id=z['sketches'][q],ap_first=ap[q,a],ap_second=ap[q,b],hit_delta=int(z['hits200'][q,a])-int(z['hits200'][q,b])) for q in (r[0],r[-1])]))
 c[k]=lst;print(k,[(n,round(row[n]['mean'],6),np.round(row[n]['ci95'],6)) for n in ['protect','net','ap','FP','CLIP']])
write('examples.json',c);print((D/'metrics.csv').read_text()[:1700]);print('drift',[(u['mode'],u['case'],u['topk']['200']) for u in read(D/'validation.json')['shards'][0]['drift']])
