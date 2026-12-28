"""Post hoc only. Use labels after ranking, never as part of a method."""
import numpy as np, hashlib,json
from pathlib import Path as P
here=P(__file__).resolve().parent
r=here.parents[2]/'.method-worktrees/paired-detailed-language/docs/results/one-sketch/sq_full08'
f=r/'paired.npz';j=json.loads((r/'summary.json').read_bytes());assert hashlib.sha256(f.read_bytes()).hexdigest()==j['paired_sha256']
t=np.load(f);a=t['ap_all'].astype(float)*100;h=t['hits200'].astype(int);c=t['class_ids'];classes=t['classes'];m=list(t['modes']);assert h.shape==(14179,49) and len(set(t['sketches']))==14179
base=[m.index(x) for x in ['CLIP','B1:short:short','Z:short:short','z:short:short']];assert len(classes)==25
print('sha',j['paired_sha256']);print('reference: count, classes, AP, share of loss, hits max across 49: zero / <20, CLIP / B1 / Z / z <20 and >=100')
for ib in base:
 print(m[ib],a[:,ib].mean(),h[:,ib].mean(),(h[:,ib]==0).sum(),(h[:,ib]<20).sum())
 for g in [h[:,ib]==0,h[:,ib]<20,h[:,ib]>=100]:
  print(g.sum(),len(set(c[g])),round(a[g,ib].mean(),3),round(100*(100-a[g,ib]).sum()/(100-a[:,ib]).sum(),2),(h[g].max(1)==0).sum(),(h[g].max(1)<20).sum(),(h[g][:,base]<20).sum(0),(h[g][:,base]>=100).sum(0))
for k in (1,20,100):
 g=h.max(1)<k;loss=100-a[:,base];print('all below',k,'n classes loss(pp)',g.sum(),len(set(c[g])),(loss*g[:,None]).mean(0).round(4));print(sorted([(int((g&(c==i)).sum()),str(x)) for i,x in enumerate(classes)],reverse=True)[:6]);print('examples',t['sketches'][g][:3])
for ix in base[1:]:
 g=(h[:,ix]==0)&(h[:,0]>=20);print(m[ix],'zero where CLIP has >=20',g.sum(),len(set(c[g])),t['sketches'][g][:2])

# At fixed initial hit bins, rank gains on a sketch do not imply broad recovery.
b,z0,z=base[1:];cl=base[0];bind=[0,1,20,100,201]
for i,jj in [(cl,z0),(cl,z),(z0,z)]:
 print('rows / columns: 0, 1-19, 20-99, 100-200',m[i],m[jj]);print(np.histogram2d(h[:,i],h[:,jj],bins=[bind,bind])[0].astype(int))
 g=(h[:,i]>=20)&(h[:,jj]==0);da=a[g,jj]-a[g,i];print('affected, AP movements +/- , avg dAP, hits lost',len(da),sum(da>0),sum(da<0),da.mean().round(4),round(h[g,i].mean(),3));print('counts by class',sorted([(int((g&(c==k)).sum()),str(x)) for k,x in enumerate(classes)],reverse=True)[:6])
 for q in np.flatnonzero(g)[np.argsort(da)[[0,len(da)//2,-1]]]:print(t['sketches'][q],h[q,base],a[q,base].round(2))
for k in [1,20,100]:
 g=h.max(1)<k;print('all fail threshold',k, 'if exclude butterfly',sum(g&(c!=list(classes).index('butterfly'))))
for i in base:
 g=(h[:,i]>=100)&(a[:,i]<50);print('hits>=100 AP<50',m[i],g.sum(),len(set(c[g])),np.round((100-a[g,i]).sum()/len(c),4))

print('Cumulative hard counts Z, z, B1, CLIP, all prompts')
g=np.ones(len(c),bool)
for i in [z0,z,b,cl]:
 g&=h[:,i]<20;print(m[i],g.sum())
print('common all',sum(h.max(1)<20))
assert [sum((h[:,z0]<20)&(h[:,z]<20)),sum(g),sum(h.max(1)<20)]==[1602,1170,804]
G=(h[:,z0]>=100)&(h[:,z]==0)
print('Z to z; 100+ to blank, classes; AP up hits down:',sum(G),len(set(c[G])),sum((a[:,z]>a[:,z0])&(h[:,z]<h[:,z0])))
print('class,n,common<20,common0,Z->z crossing below/above 20,100+ to 0,delta AP,delta hits')
for k,name in enumerate(classes):
 g=c==k;L=h[g,z0];H=h[g,z];print(name,sum(g),sum(h[g].max(1)<20),sum(h[g].max(1)==0),sum((L>=20)&(H<20)),sum((L<20)&(H>=20)),sum(G&g),round((a[g,z]-a[g,z0]).mean(),4),round((H-L).mean(),3))
