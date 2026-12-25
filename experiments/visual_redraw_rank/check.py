from pathlib import Path
import numpy as np, json, csv
r=Path('ket-qua/anh-anh/P190');z=np.load(r/'agg.npz');old=np.load(r.parent/'P188/agg.npz')
a=z['data'];n=z['n'];g=z['ap'];ny=z['cls'];assert a.shape==(25,2,2,2,12) and ny.sum()==14179 and g.shape==(25,2,12)
np.testing.assert_array_equal(n,old['n']);f=old['data']
for t,(b,e) in enumerate([(11,12),(15,1)]):np.testing.assert_allclose(a[:,:,:,t,4],f[:,:,:,e,4]-f[:,:,:,b,4],atol=1.e-8)
with (r.parent/'P144/metrics.csv').open('r',encoding='utf8')as fh:metrics={v['mode']:float(v['mAP'])for v in csv.DictReader(fh)}
for t,(b,e)in enumerate([('A10','B10'),('A11','FP')]):assert abs(g[:,t,4].sum()*100/ny.sum()-(metrics[e]-metrics[b]))<1e-6
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
def stats(x,den):
 d=B@den;assert np.all(d>0);q=(B@x)/d[:,None];out={k:stat(q[:,i]*(100 if i in [4,5,6,7,8,9,11] else 1))for i,k in enumerate(('fixed','broken','in','out','ap','ap200','first','second','third','deep','net200','auc'))};out['half']=stat(100*(q[:,9]-.5*q[:,4]));return out
ans={'whole':{}};flags=[]
for i,s in enumerate(('10','11')):
 t=stats(g[:,i],ny);t['counts']=g[:,i,:4].sum(0).astype(int).tolist();ans['whole'][s]=t;print(s,t)
for i,key in enumerate(('Psham','CLIP')):
 den=n[:,i,0];ans[key]={}
 for name,x in [('low',a[:,i,0]),('high',a[:,i,1]),('gap',a[:,i,1]-a[:,i,0])]:
  vals={'10':stats(x[:,0],den),'11':stats(x[:,1],den),'sum':stats(x.sum(1),den)}
  ans[key][name]=vals
  print(key,name,'AUC, AP, deep AP',[(k,d['auc'],d['ap'],d['deep']) for k,d in vals.items()])
 sel=ans[key];diff=sel['gap'];flags.append([diff[k]['auc'][1]>0 for k in ('10','11')]+[diff['sum']['half'][1]>0,all(sel['low'][k]['auc'][1]>0 for k in ('10','11'))])
 ans[key]['counts']=n[:,i].sum(0).tolist();print(key,'half',diff['sum']['half'])
ans["passed"]=flags[0]+[all(flags[1])];ans['sensitivity']=flags[1];print(ans['passed'],flags)
(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode())
