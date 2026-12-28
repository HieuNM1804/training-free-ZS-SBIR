from pathlib import Path as P
import hashlib,json,numpy as np
r=P(__file__).resolve().parents[3]/'.method-worktrees/paired-detailed-language/docs/results/one-sketch/sq_full08'
f=r/'paired.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((r/'summary.json').read_bytes())['paired_sha256']
z=np.load(f);a=z['ap_all'].astype(float)*100;h=z['hits200'];M=list(z['modes']);assert len(a)==14179
print('Ext1 dev, post hoc sensitivity, not an inference rule. N, >=1 and >=20 true photos in top200.')
for n in ['B1','z','Z']:
 I=np.array([[M.index(':'.join((n,u,v))) for v in ('short','shape','plain','light')] for u in ('short','shape','plain','ink')]);k=I[0,0];x=h[:,I];b=h[:,k]==0;print(n,'zero',b.sum(),'avg AP',round(a[b,k].mean(),2),'total loss contribution',round(np.mean(b*(100-a[:,k])),3))
 for t in [1,20]:
  q=x[:,1:,0].max(1)>=t;p=x[:,0,1:].max(1)>=t;any16=x.max((1,2))>=t
  g=np.stack([b&q&~p,b&p&~q,b&q&p,b&~q&~p&any16,b&~any16]);assert np.array_equal(g.sum(0),b.astype(int))
  print(t,'sketch only, photo only, either, combo only, neither',g.sum(1).tolist())
  print('loss contribution',np.round((g*(100-a[:,k])).mean(1),3).tolist())
  print('ceiling if magically fixing to AP 100 just for those that cross threshold',round(np.mean(b*any16*(100-a[:,k])),4))
 for i,j in [(0,2),(2,0),(2,2)]:
  v=I[i,j];c=h[:,v]==0;diff=a[:,v]-a[:,k];print(M[v],'saved/new',sum(b&~c),sum(~b&c),'net hits',(h[:,v].astype(float)-h[:,k]).mean().round(3),'AP gain partition zero/nonzero',np.round([(diff*b).mean(),(diff*~b).mean()],4).tolist())
 e=a[:,I[2,2]]-a[:,I[2,0]]-a[:,I[0,2]]+a[:,I[0,0]];print('2x2 AP interaction',round(e.mean(),4))
