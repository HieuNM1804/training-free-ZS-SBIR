"""Secondary analysis. Paired side contrast and direction-by-radius, after scoring."""
import report,numpy as np
m,z=report.load();bs=report.Bootstrap(z['class_ids']);ap=z['ap_all'].astype(float)*100
assert m['modes'][5:]==['M','KV','K','V','VK','Ksk','Vsk','Kph','Vph']
group=report.D.parent/'P184/group.npy';assert report.sha(group.read_bytes())=='91656b46c8e355f60401ec6792eb060b0ca2f51de591df45c6b21289d70aa5d0'
g=np.load(group);assert g.sum()==2291 and np.all(ap[g,4]<50)
def test(v):return {k:bs.ci(bs.total(s*v),bs.total(s.astype(float))) for k,s in [('all',np.ones_like(g)),('hard',g),('other',~g)]}
v=ap.T
w={k:test(x)for k,x in [('sides',(v[12]-v[13])-(v[10]-v[11])),('angle',(v[6]-v[8])-(v[7]-v[9])),('K-VK',v[7]-v[9]),('KV-V',v[6]-v[8]),('KV-Psham',v[6]-v[4]),('Vph-M',v[13]-v[5]),('Kph-M',v[12]-v[5])]}
report.write('interaction.json',dict(posthoc=True,paired=w))
for k,row in w.items():print(k,[[round(h,3) for h in [v['mean'],*v['ci95']]]for v in row.values()])
