from report import *
meta,z=load();bs=Bootstrap(z['class_ids']);stats=lambda v:bs.ci(bs.total(v));x=100*z['path_data'][:,3:];s=x.sum(1);out={}
for k,row in read(D/'decision.json')['comparisons'].items():
 i,j=[MODES.index(l) for l in k.split('-')];q=out[k]={}
 for h,name in enumerate(['front','middle','tail','full']):
  d=x[:,h] if h<3 else s
  def fv(l):
   a,b=d[:,l,4:6].T;r=a+b
   return r,np.divide(a-b,r,out=np.zeros_like(a),where=r>0)
  r,u=fv(i);t,v=fv(j);m=np.minimum(r,t);a=m*(u-v);b=(r-m)*u-(t-m)*v;w=d[:,i]-d[:,j]
  np.testing.assert_allclose(a+b,w[:,4]-w[:,5],atol=1.e-9)
  q[name]={l:stats(y) for l,y in zip(['fixed','broken','volume','matched','surplus','net','ap'],[w[:,4],w[:,5],r-t,a,b,a+b,w[:,10]])}
  q[name]['both']=int((m>0).sum());q[name]['available']=int((d[:,1,3]>0).sum());q[name]['opportunities']=int(d[:,1,0].sum()/100)
  if h in (0,3):print(k,name,q[name]['both'],q[name]['available'],[(l,round(float(y['mean']),4),list(np.round(y['ci95'],4).tolist())) for l,y in q[name].items() if l in ['fixed','broken','net','matched','volume']])
write('volume_posthoc.json',out)
print(meta['pairs']);print('validation',[(r['latency_ms'],r['queries']) for r in read(D/'validation.json')['shards']]);print('keys',list(read(D/'paired.json')));print('gallery',str(read(D/'validation.json')['gallery'])[:120]);print('time',[read(D/f'proof/{i}/final/image/full/summary.json')['seconds'] for i in (0,1)])
