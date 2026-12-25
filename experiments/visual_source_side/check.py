from pathlib import Path
import numpy as np, json, hashlib, re
r=Path('ket-qua/anh-anh/P150');d=r.parent/'P147'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'visual.tgz')==json.loads((d/'validation.json').read_bytes())['bundle']
subsets=[];x=[];y=[];q=[];label=[];seg=[]
for f in sorted((d/'segments').glob('*/*.json')):
 m=json.loads(f.read_bytes());u=f.with_suffix('.npz');assert sha(u)==m['sha'];seg.append(m['sha'])
 idx=[m['modes'].index(k)for k in ['CLIP','FP','B10','A11','AB','BA']]
 with np.load(u)as a:
  prev=d.parent/'P144'/u.relative_to(d)
  assert sha(prev)==json.loads(prev.with_suffix('.json').read_bytes())['sha']
  with np.load(prev) as b:
   np.testing.assert_array_equal(a['sketches'],b['sketches'])
   np.testing.assert_array_equal(a['ap_all'][:,idx[:4]],b['ap_all'][:,[0,1,12,15]])
   np.testing.assert_array_equal(a['path_data'][:,7,idx[:4]],b['path_data'][:,8,[0,1,12,15]])
  subsets.append(a['path_data'][:,:2,idx].astype(float))
  x.append(a['path_data'][:,7,idx]);y.append(a['ap_all'][:,idx].astype(float));q.extend(a['sketches'].tolist());label.extend(a['class_ids'].tolist())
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
 for k,v in M.items():
  bb,aa,ab,ba=v[:,2:].T
  out[k]=dict(sketch=ci(ab-bb,w),photo=ci(ba-bb,w),interaction=ci(aa-ab-ba+bb,w),difference=ci(ba-ab,w),combined=ci(aa-bb,w))
  assert abs(sum(out[k][n][0] for n in ('sketch','photo','interaction'))-out[k]['combined'][0])<1e-9
 neg=lambda k:out[k]['difference'][2]<0
 out['H1']=all(neg(k) for k in ('I','source_auc'))
 out['H2']=out['H1'] and all(neg(k)for k in ('C','other_AP','AP'))
 res[mode]=out
 print(mode,out['H1'],out['H2'],{k:v['difference'][:3]for k,v in out.items()if isinstance(v,dict)})
assert (d/'whole-vs-segments.json').exists() and (d/'decision.json').exists()
# E is a subset of strict original errors. The aggregate table allows
# exact recovery of residual FP errors in E, not their overlap with BA wins.
h=np.concatenate(subsets)
assert np.isfinite(h).all()
for name,t in [('B10_right_A11_wrong',h[:,0]),('all_strict_CLIP',h.sum(1))]:
 m=t[:,0,0];np.testing.assert_allclose(t[:,:,0],m[:,None]+np.zeros_like(t[:,:,0]),atol=1e-9)
 assert np.all(t[:,0,1:3]==0)
 if name.startswith('B10'):
  np.testing.assert_allclose(t[:,2,1],m,atol=1.e-9);assert np.all(t[:,3,1:3]==0)
 q=np.maximum(0,m-t[:,1,1]-t[:,1,2]);win=t[:,4:,1]
 def ratio(v,w):return ci(100*np.divide(v,w,out=np.zeros_like(w),where=w>0),w)
 lower=np.maximum(win+q[:,None]-m[:,None],0);upper=np.minimum(win,q[:,None])
 res[name]=dict(error_mass=ci(100*m,np.ones(len(m))),FP_wrong_mass=ci(100*q,np.ones(len(q))),
    BA_AB=ratio(win[:,1]-win[:,0],m),AB=ratio(win[:,0],m),BA=ratio(win[:,1],m),
    lower_BA_AB_given_FP_wrong=ratio(lower[:,1]-upper[:,0],q),upper_BA_AB_given_FP_wrong=ratio(upper[:,1]-lower[:,0],q))
blob=json.dumps(res,indent=2,allow_nan=False).encode();f=r/'decision.json'
if f.exists():assert f.read_bytes()==blob
else:f.write_bytes(blob)
