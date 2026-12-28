from pathlib import Path as P
import hashlib,json,numpy as np
r=P(__file__).resolve().parents[3]/'.method-worktrees/paired-detailed-language/docs/results/one-sketch/sq_full08'
f=r/'paired.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((r/'summary.json').read_bytes())['paired_sha256']
z=np.load(f);m=list(z['modes']);h=z['hits200'].astype(int);a=z['ap_all'].astype(float)*100
assert len(a)==14179 and h.min()>=0 and h.max()<=200
# Retrospective sensitivity only. No labels or other sketches used for ranking.
I=np.array([[m.index(':'.join(('z',u,v))) for v in ('short','shape','plain','light')] for u in ('short','shape','plain','ink')]);i=I[0,0];j=m.index('Z:short:short');c=z['class_ids']
print('P08 full. Starting point: z short:short. All selection post hoc.')
for tag,g,k in [('Z>=100 z=0', (h[:,j]>=100)&(h[:,i]==0),20), ('Z>=20 z<20',(h[:,j]>=20)&(h[:,i]<20),20),('Z<20 z<20',(h[:,j]<20)&(h[:,i]<20),20),('all',np.ones(len(c),bool),20)]:
 print(tag,'count',g.sum(),'classes',len(set(c[g])))
 x=h[g][:,I];b=x[:,0,0]<k;q=x[:,1:,0].max(1)>=k;p=x[:,0,1:].max(1)>=k;e=x.max((1,2))>=k
 r=np.stack([b&q&~p,b&p&~q,b&q&p,b&~q&~p&e,b&~e]);assert np.array_equal(r.sum(0),b.astype(int)); print('>=20 oracle: sketch only, photo only, either, both required, never',r.sum(1).tolist())
 print('mode, cross up/down 20, delta AP within group, delta hit count')
 for y in [*I[1:,0],*I[0,1:],j]:
  w=h[g,y];print(m[y],int(sum(b&(w>=k))),int(sum(~b&(w<k))),round(float((a[g,y]-a[g,i]).mean()),3),round(float((w-x[:,0,0]).mean()),3))
