from pathlib import Path
import json,runpy,contextlib,io
import numpy as np
P=Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):v=runpy.run_path(str(P/'photo-test.py'))
y,ap,z,stats=[v[x]for x in ['y','ap','z','stats']]
ans={}
for name,i in [('ProfileP',17),('RanksP',14),('OnlyP',11),('Joint',9)]:
 a=100*(ap[:,i].astype(float)-ap[:,8]);s=z[:,7,i,1]-z[:,7,8,1];c=z[:,7,i,0]-z[:,7,8,0];b=z[:,7,i,2]-z[:,7,8,2]
 up=a>0;down=s>0;both=up&down;strict=both&(b<0);same=strict&(c<0);back=down&(c<0)
 counts={k:int(t.sum())for k,t in dict(ap_up=up,within_worse=down,both=both,both_win_worse=strict,also_global_better=same,global_better_within_worse=back,ap_down_within_better=(a<0)&(s<0)).items()}
 ratio=stats(100*both);classes=int(sum(np.bincount(y,weights=both)>0))
 ans[name]=dict(counts=counts,percentage=ratio[:3],classes=classes,ap_share=float(a[both].sum()/np.maximum(a,0).sum()),conditional_pct=float(100*both.sum()/up.sum()))
 print(name,ans[name])
f=P/'overlap.json';payload=(json.dumps(ans,indent=2,allow_nan=False)+'\n').encode()
if f.exists():assert f.read_bytes()==payload
else:f.write_bytes(payload)
