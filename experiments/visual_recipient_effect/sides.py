"""Post hoc matched 2x2 and comparison with P115. No new ranks."""
from report import *
meta,z=load();bs=Bootstrap(z['class_ids']);m=meta['modes']
assert m[11:]==['Sketch','Photo']
old=np.empty((14179,4));seen=np.zeros(14179,int)
for dev in (0,1):
 for pp in sorted((D.parent/'P115/segments'/str(dev)).glob('*.json')):
  q=read(pp);f=pp.with_suffix('.npz');assert sha(f.read_bytes())==q['sha']
  sl=slice(2*q['start']+dev,2*q['stop']+dev,2)
  with np.load(f)as x:
   np.testing.assert_array_equal(x['sketches'],z['sketches'][sl]);np.testing.assert_array_equal(x['class_ids'],z['class_ids'][sl])
   for kk in ['ap_all','ap200','hits200','p100']:
    np.testing.assert_array_equal(x[kk][:,[0,1,2,6,8,13,14]],z[kk][sl,:][:,[0,1,2,3,4,5,7]])
   old[sl]=x['ap_all'][:,[10,11,5,6]];seen[sl]+=1
assert np.all(seen==1)
f,q,p,b=100*z['ap_all'][:,[1,11,12,6]].astype(float).T
q0,q1,p0,p1=100*old.T
stat=lambda x:bs.ci(bs.total(x))
res={k:stat(x)for k,x in dict(photo_minus_sketch=p-q,interaction=b-q-p+f,photo_minus_Psham=p-100*z['ap_all'][:,4].astype(float),p_full=p-p1,q_full=q-q1,p_off=p-p0,q_off=q-q0,asymmetry_full=(p-p1)-(q-q1),asymmetry_off=(p-p0)-(q-q0),base_full=p1-q1,base_off=p0-q0).items()}
write('interaction.json',res)
for k,r in res.items():print(k, np.round([r['mean'],*r['ci95']],4),r['up'])
