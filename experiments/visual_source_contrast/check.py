from pathlib import Path
import numpy as np, json, hashlib, re
r=Path('ket-qua/anh-anh/P149');d=r.parent/'P144'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'visual.tgz')==json.loads((d/'validation.json').read_bytes())['bundle']
x=[];y=[];q=[];label=[];seg=[]
for f in sorted((d/'segments').glob('*/*.json')):
 m=json.loads(f.read_bytes());u=f.with_suffix('.npz');assert sha(u)==m['sha'];seg.append(m['sha'])
 idx=[m['modes'].index(k)for k in ['CLIP','FP','B10','A11']]
 with np.load(u)as a:
  x.append(a['path_data'][:,8,idx]);y.append(a['ap_all'][:,idx].astype(float));q.extend(a['sketches'].tolist());label.extend(a['class_ids'].tolist())
s=np.concatenate(x);ap=np.concatenate(y);c=np.asarray(label)
assert len(seg)==142 and len(q)==len(set(q))==14179 and len(set(label))==25
names=[re.sub(r'-\d+$','',Path(k).stem) for k in q]
_,inv,num=np.unique([str(i)+'/'+k for i,k in zip(c,names)],return_inverse=True,return_counts=True);assert len(num)==2500,(len(num),q[0]);unit=1/num[inv];assert np.isclose(unit.sum(),2500)
B=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
def ci(v,w):
 n=np.bincount(c,weights=v*w);d=np.bincount(c,weights=w);assert d.sum()>0;valid=B@d>0
 if not (d>0).all():print('eligible',int((d>0).sum()),'valid draws',int(valid.sum()))
 t=n.sum()/d.sum();p=np.quantile((B@n)[valid]/(B@d)[valid],[.025,.975]);return [float(t),*p.tolist(),int((n>0).sum()),int((d>0).sum()),int(valid.sum())]
I,C=s[:,:,3],s[:,:,4]
M={'I':I,'C':C,'G':I+C,'source_auc':100*s[:,:,2],'other_AP':100*s[:,:,5],'AP':100*ap}
assert np.isfinite(s).all() and np.all(s[:,:,5]<=ap+2e-7)
assert abs(ap[:,0].mean()*100-30.160710)<1e-5
assert np.array_equal(np.unique(c),np.arange(25))
res={'n':len(q),'sources':len(num),'shards':len(seg),'input':hashlib.sha256(''.join(seg).encode()).hexdigest(),'plan':sha(r/'plan.md')}
for mode,w in [('sketch',np.ones(len(c))),('source',unit)]:
 out={}
 for key,a,b in [('MLP11',1,3),('Att11',3,2),('Block11',1,2),('FP_CLIP',1,0)]:
  v={k:ci(u[:,a]-u[:,b],w)for k,u in M.items()}
  v['contrast']=ci((I[:,a]<I[:,b])*100.,w*(C[:,a]>C[:,b]));v['incidence']=ci((C[:,a]>C[:,b])*100.,w)
  assert abs(v['I'][0]+v['C'][0]-v['G'][0])<1e-10
  out[key]=v
 x=out['MLP11'];out['H1']=all(x[k][1]>0 for k in ('C','other_AP')) and all(x[k][2]<0 for k in ('I','source_auc'))
 out['H2']=out['H1'] and x['G'][1]>0 and x['contrast'][1]>50
 res[mode]=out
 print(mode,out['H1'],out['H2'],x)
print('others',{k: {a: [round(t,5) for t in v[:3]] for a,v in res['sketch'][k].items()} for k in ('Att11','Block11','FP_CLIP')})
blob=json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False).encode();f=r/'decision.json'
if f.exists():assert f.read_bytes()==blob
else:f.write_bytes(blob)
