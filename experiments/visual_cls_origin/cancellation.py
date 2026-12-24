"""Does a similar mean gain hide harm on different queries? Post hoc on P111 only."""
from report import *
meta,z=load();b=Bootstrap(z['class_ids']);d=z['ap_all'].astype(float)*100
a=d[:,2]-d[:,1];s=d[:,11]-d[:,1];out={}
for key,mask in [('both_gain',(a>0)&(s>0)),('both_harm',(a<0)&(s<0)),('only_q',(a>0)&(s<0)),('only_s',(s>0)&(a<0)),('opposite',a*s<0),('tie',a*s==0)]:
 t=dict(n=int(mask.sum()),pct=b.ci(b.total(mask*100.)),q_contrib=b.ci(b.total(a*mask)),s_contrib=b.ci(b.total(s*mask)))
 out[key]=t;print(key,t['n'],t['pct']['mean'],t['pct']['ci95'],t['q_contrib']['mean'],t['s_contrib']['mean'])
assert sum(r['n'] for k,r in out.items() if k!='opposite')==len(a)
p,n,sd=z['path_data'][:,3,0,0].transpose(1,0,2);m=p-n
for i in (2,11,10,5,6):
 r=(m[:,i]-m[:,1])*(1/sd[:,i]+1/sd[:,1])/2
 u=(m[:,i]+m[:,1])*(1/sd[:,i]-1/sd[:,1])/2
 np.testing.assert_allclose(r+u,m[:,i]/sd[:,i]-m[:,1]/sd[:,1],atol=1e-12)
 out[MODES[i]]=t={k:b.ci(b.total(v)) for k,v in dict(raw=m[:,i]-m[:,1],standard=r+u,location=r,scale=u,sd_percent=100*(sd[:,i]/sd[:,1]-1)).items()}
 print(MODES[i],[(k,round(v['mean'],5),np.round(v['ci95'],5).tolist()) for k,v in t.items()])
write('cancellation.json',out)
