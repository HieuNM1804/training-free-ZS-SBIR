from pathlib import Path
import hashlib,json,numpy as np
r=Path('ket-qua/anh-anh/P113b');out=r.parent/'P145';rd=lambda p:json.loads(p.read_bytes());val=rd(r/'validation.json');rows=[];ids=[];y=[]
for g in (0,1):
 files=sorted((r/f'segments/{g}').glob('*.npz'));hs=val['shards'][g]['segments'];assert len(files)==len(hs)==71
 for f,h in zip(files,hs):
  assert hashlib.sha256(f.read_bytes()).hexdigest()==h
  m=rd(f.with_suffix('.json'));assert m['modes'][7:11]==['Q10','P10','QA11','PA11']
  with np.load(f) as z:
   x=z['path_data'].sum(1);p=z['pair_changes'];n=z['joint'].sum((1,2,3));a=np.zeros_like(z['ap_all'],float)
   for i in range(2,16):
    q=p[:,m['pairs'].index([i,1])];a[:,i]=(q[:,0]-q[:,1])/n
   ids.extend(z['sketches']);y.extend(z['class_ids']);rows.append((100*z['ap_all'].astype(float),100*z['ap200'].astype(float),z['hits200'].astype(float),100*a,x[:,1:17,5],x[:,17:33,5],x[:,0,5],x[:,0,7]))
assert len(set(ids))==len(ids)==14179
ap,k,h,acc,M,P,w,u=map(np.concatenate,zip(*rows));assert (w>=u-1e-9).all();draw=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
def ci(a,d):
 b=np.bincount(y,weights=a);t=np.bincount(y,weights=d);l=(b.sum()-b)/(t.sum()-t);return [b.sum()/t.sum(),*np.quantile((draw@b)/(draw@t),[.025,.975]),l.min(),l.max()]
res={}
for name,A,d in [('ap_all',ap,np.ones(len(y))),('ap200',k,np.ones(len(y))),('hits200',h,np.ones(len(y))),('pair',acc,np.ones(len(y))),('margin',M,w),('persistent',P,u),('rest',M-P,w-u)]:
 B=A[:,4]-A[:,7]-A[:,8]+A[:,1];C=A[:,5]-A[:,9]-A[:,10]+A[:,1];res[name]={i:ci(v,d) for i,v in [('B',B),('A',C),('D',C-B)]};print(name,np.round(res[name]['D'],7),rd(r/'sides.json').get(name,{}).get('attn_coupling',{}).get('mean'))
res['gates']={k:max(res[k]['D'][2:])<0 for k in ('ap_all','pair','margin','persistent','rest')};print(res['gates']);(out/'decision.json').write_text(json.dumps(res,default=lambda x:x.item(),indent=2))
