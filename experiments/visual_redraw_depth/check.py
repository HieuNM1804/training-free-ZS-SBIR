from pathlib import Path
import numpy as np,json
r=Path('ket-qua/anh-anh/P188');info=json.loads((r/'source.json').read_bytes());names=info['modes']
z=np.load(r/'agg.npz');n=z['n'];a=z['data'];assert a.shape==(25,2,2,20,5) and n.shape==(25,2,2) and np.isfinite(a).all()
ref=np.load(r.parent/'P186/agg.npz');np.testing.assert_array_equal(n[:,0],ref['n'][:,0]);np.testing.assert_allclose(a[:,0,:][:,:,[0,10,1,4],4],ref['data'][:,0,:,:,5],rtol=0,atol=1e-6)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
ans={};passes=[]
for i,key in enumerate(('Psham','CLIP')):
 den=B@n[:,i,0];assert den.min()>0
 X=(a[:,i,1]-a[:,i,0]).reshape(25,-1);D=((B@X)/den[:,None]).reshape(-1,20,5)
 vals={m:D[:,names.index(m)] for m in names}
 side={m:vals[m] for m in ('CLIP','B9','A10','B10','A11','FP','Psham','NP','Gate10','Reverse10')}
 for k,x,y in [('att10','A10','B9'),('mlp10','B10','A10'),('att11','A11','B10'),('mlp11','FP','A11')]:side[k]=vals[x]-vals[y]
 mlp=side['mlp10']+side['mlp11'];side['sum']=mlp
 scores={k:{lab:stat(v[:,i])for i,lab in enumerate(('source_auc','I','C','other_ap','ap'))} for k,v in side.items()}
 scores['H3']=stat(mlp[:,2]-.5*vals['FP'][:,2]);scores['H4']=stat(mlp[:,2]-mlp[:,1]);scores['counts']=n[:,i].sum(0).tolist();ans[key]=scores
 passes.append([x[1]>0 for x in [scores['mlp10']['C'],scores['mlp11']['C'],scores['H3'],scores['H4']]])
 print(key,[(k,v['C'],v['I'][0],v['ap'][0])for k,v in scores.items()if 'C' in v],scores['H3'],scores['H4'])
ans['passed']=passes[0]+[all(passes[1])];ans['sensitivity']=passes[1];print(ans['passed'],passes[1]);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode())
