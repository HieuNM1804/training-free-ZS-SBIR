import numpy as np,json,hashlib,re
from pathlib import Path
D=Path('ket-qua/anh-anh')
rd=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)/25
out={};ref=None
for t in ['P207','P210']:
 d=D/t;v=rd(d/'validation.json');assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
 ids=[];labels=[];data=[];names=None
 for g in v['shards']:
  fs=sorted((d/'segments'/str(g['shard'])).glob('*.npz'));assert len(fs)==len(g['segments'])==71 and g['exit']==0
  for f,h in zip(fs,g['segments']):
   m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h and m['gallery_sha']==v['gallery']
   if names is None:names=m['modes']
   assert names==m['modes']
   with np.load(f) as z:
    ids.extend(z['sketches']);labels.extend(z['class_ids']);b=z['path_data'];data.append(np.stack((b[:,5,:,0],b[:,7,:,3]),-1))
 assert len(set(ids))==len(ids)==14179 and len(set(labels))==25
 x=np.concatenate(data);assert np.isfinite(x).all()
 if ref is None:ref=(ids,labels,v['gallery'],x[:,:9])
 else:assert ref[:3]==(ids,labels,v['gallery']) and np.array_equal(ref[3],x[:,:9])
 groups={}
 for i,q in enumerate(ids):groups.setdefault(re.sub(r'-[0-9]+[.]png$','',str(q)),[]).append(i)
 assert len(groups)==2500 and all(len(set(labels[j] for j in g))==1 for g in groups.values())
 G=[g for g in groups.values() if len(g)>1];assert len(G)==2499
 ix=np.concatenate([np.array(g)[np.triu_indices(len(g),1)[0]] for g in G]);iy=np.concatenate([np.array(g)[np.triu_indices(len(g),1)[1]] for g in G])
 weights=np.concatenate([np.full(len(g)*(len(g)-1)//2,2/(len(g)*(len(g)-1))) for g in G]);y=np.array(labels)[ix];tot=np.bincount(y,weights=weights);assert len(tot)==25 and tot.min()>0
 sets={'CLIP':[14,13,12,0],'CLS':[18,17,16,15],'Route':[10,11,8,9]} if t=='P207' else dict(DP=[5,9,10,11],DD=[12,13,14,15],PP=[16,17,18,19],PD=[20,21,22,23])
 out[t]=dict(validation=sha(d/'validation.json'),pairs=len(ix),groups=len(G))
 for name,cols in sets.items():
  a,b,c,e=cols
  print(name,[names[o] for o in cols])
  u=np.concatenate([x[:,[a,b]],x[:,[c,e]]],axis=2)
  matrices=np.concatenate([u[ix],u[iy]],axis=1)
  assert matrices.shape==(len(ix),4,4)
  vmain=np.linalg.svd(matrices,compute_uv=False)[:,-1]
  assert np.max(np.abs(vmain-np.linalg.svd(matrices.transpose(0,2,1),compute_uv=False)[:,-1]))<1e-12
  ans={}
  for eps in (1e-6,1e-5,1e-4):
   hits=vmain>4*eps
   by=np.bincount(y,weights=weights*hits)/tot*100
   ci=np.quantile(W@by,[.025,.975]);up=int((by>10).sum())
   ans[str(eps)]=dict(pairs=int(hits.sum()),mean=float(by.mean()),ci=ci.tolist(),up=up,passed=bool(ci[0]>10 and up>=17),by_class=by.tolist())
  out[name]=dict(levels=ans,maximum=float(vmain.max()),median=float(np.median(vmain)),names=[names[o] for o in cols])
  m=ans['1e-05'];print(len(ix),[round(t['mean'],4) for t in ans.values()],m['ci'],m['up'],m['pairs'],vmain.max())
assert out['CLIP']['levels']['1e-05']['pairs']==0
out['verdict']={h:all(out[k]['levels']['1e-05']['passed'] for k in sets) for h,sets in [('H1',['Route']),('H2',['DP','DD','PP','PD'])]}
print(out['verdict'])
(D/'P227/decision.json').write_bytes((json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode())
