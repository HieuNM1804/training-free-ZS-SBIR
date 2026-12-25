from transfer import d,rd,sha,lock
import numpy as np,json
m=rd(d/'result.json');assert rd(d/'lock.json')==lock and sha((d/'agg.npz').read_bytes())==m['sha']
z=np.load(d/'agg.npz');n=z['n'];s=z['s'];old=np.load(d.parent/'P134/agg.npz')['s'];assert n.sum()==14179
np.testing.assert_allclose(s[...,[1,2,24,25,21,15,6]],old[...,[0,1,2,3,4,6,9]],atol=1e-8)
np.testing.assert_allclose(s[...,7]+s[...,8],s[...,6],atol=1e-9)
np.testing.assert_allclose(s[...,22]+s[...,23],s[...,9],atol=1e-9)
b=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
def ci(x,y=n):
 assert y.min()>0
 u=b@x/(b@y);return (100*np.array([x.sum()/y.sum(),*np.quantile(u,[.025,.975])])).tolist()
results={}
for j,k in enumerate(['nearest','uniform']):
 for l,name in enumerate(['Qfix','Pfix','FP']):
  for t,tag in enumerate(['','_wrong']):
   v=s[:,j,t,l].T
   r=results[k+'_'+name+tag]={a:ci(v[i]) for i,a in enumerate('mass fix harm ucorrect ufixed oldfixed du dx dy cu cv cu_fix cv_fix cu_harm cv_harm tie cu_strict cv_strict gain loss jcorrect cross cu_pos cu_neg flip double'.split())}
   r.update(sat=ci(v[3],v[0]),sat_rep=ci(v[4],v[1]),rev=ci(v[20],v[0]),dominant=ci(v[9]-v[10]),excess=ci(v[9]-s[:,j,1,l,9]))
   if j and (not t or not l):print(k,name,tag,[(h,np.round(r[h],4).tolist()) for h in ['sat','sat_rep','rev','du','cu','cv','dominant','excess']])
r=results['uniform_Qfix'];g=dict(saturation=(r['sat'][1]>90 and r['sat_rep'][1]>90 and r['du'][1]>0),dominant=(r['dominant'][1]>0 and r['excess'][1]>0));print(g);(d/'decision.json').write_text(json.dumps(dict(results=results,gates=g),indent=2))
