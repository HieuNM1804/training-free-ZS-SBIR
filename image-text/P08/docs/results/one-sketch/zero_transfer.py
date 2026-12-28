from pathlib import Path as P
import numpy as np,sys,json
r=P(__file__).parent;o=r/sys.argv[1];z=np.load(o/'paired.npz');m=list(z['modes']);c=z['class_ids'];h=z['hits200'];a=z['ap_all'].astype(float)*100;p=z['p100']*100
report={}
for name in ['B1','z','Z']:
 k=m.index(name+':short:short');j=m.index(name+':short:plain');H=h[:,k]==0;support=h[:,k:k+16].max(1)
 def dist(t):return [round(v,3) for v in np.quantile(t,[0,.25,.5,.75,1]).tolist()] if len(t) else []
 def count(t):return int(t.sum())
 I=H&(h[:,0]>0);mask=(h[:,j]==0)&~H
 e=report[name]=dict(zero=count(H),persistent=count(support==0),clip_any=count(I),clip100=count(I&(h[:,0]>=100)),clip_hits=dist(h[I,0]),clip_ap=dist(a[I,0]),empty_all16_clip100=count((support==0)&(h[:,0]>=100)),new_plain=count(mask),old_hits=dist(h[mask,k]),at_least100=count(mask&(h[:,k]>=100)),classes={str(x):int((I&(c==i)).sum()) for i,x in enumerate(z['classes'])})
 print(name,list(e.values())[:-1]);ix=np.flatnonzero(I);ix=ix[np.argsort(-h[ix,0])[:3]];print([(str(z['sketches'][i]),h[i,0].item(),round(a[i,0],2),round(a[i,k],2),support[i].item()) for i in ix])
(o/'zero_transfer.json').write_text(json.dumps(report,indent=2))
