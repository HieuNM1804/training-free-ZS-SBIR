from pathlib import Path as P
import hashlib,json,numpy as np
r=P(__file__).resolve().parents[3]/'.method-worktrees/paired-detailed-language/docs/results/one-sketch/sq_full08'
f=r/'paired.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((r/'summary.json').read_bytes())['paired_sha256']
z=np.load(f);m=list(z['modes']);h=z['hits200'].astype(int);a=z['ap_all'].astype(float)*100
assert len(a)==14179 and h.min()>=0 and h.max()<=200
for n in ('Z','z','B1'):
 i=m.index(n+':short:short');j=m.index(n+':short:plain');v=h[:,i];res=100-a[:,i];delta=a[:,j]-a[:,i];oracle=(a[:,0]-a[:,i]).clip(min=0)
 print(n,'mAP, loss, label oracle improvement CLIP vs reader, plain delta',np.round([100-res.mean(),res.mean(),oracle.mean(),delta.mean()],4));print('hits n avgAP loss share oracleDelta plainDelta clipGe20')
 for l,u in ((0,0),(1,19),(20,99),(100,179),(180,199),(200,200),(100,200),(180,200)):
  g=(v>=l)&(v<=u);print(f'{l}:{u}',g.sum(),*[round(x,4) for x in (a[g,i].mean(),np.mean(g*res),100*res[g].sum()/res.sum(),np.mean(g*oracle),np.mean(g*delta))],sum(g&(h[:,0]>=20)))
 g=(v==200);print('perfect head AP percentiles',np.percentile(a[g,i],[5,25,50,75,95]).round(3),'AP below 75',sum(g&(a[:,i]<75)))
 assert np.isclose(sum(np.mean((v==b)*res) for b in range(201)),res.mean())
