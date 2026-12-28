from pathlib import Path as P
import hashlib,json,numpy as np
r=P(__file__).resolve().parents[3]/'.method-worktrees/paired-detailed-language/docs/results/one-sketch/sq_full08'
f=r/'paired.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((r/'summary.json').read_bytes())['paired_sha256']
z=np.load(f);m=list(z['modes']);h=z['hits200'].astype(int);a=z['ap_all'].astype(float)*100
assert len(a)==14179 and h.min()>=0 and h.max()<=200
# Post hoc matched comparison of already sealed rankings; never feeds retrieval.
c=z['class_ids']; C=np.unique(c); assert len(C)==25
modes=[n[2:] for n in m if n.startswith('Z:')]; modes.remove('short:short'); modes=['short:short']+modes
J,K=([m.index(v+':'+n) for n in modes] for v in ('Z','z')); assert len(J)==len(K)==16
U,V=h[:,J],h[:,K];D=a[:,K]-a[:,J]; print('Rows always Z to z; AP difference z minus Z, points')
for k in (1,20,100):
 lost=(U>=k)&(V<k); won=(V>=k)&(U<k)
 print('cutoff',k,'lost, won per prompt pair, same photos and sketch')
 print([(str(n),int(l),int(w)) for n,l,w in zip(modes,lost.sum(0),won.sum(0))])
 for name,x in [('lost',lost),('won',won)]:
  w=x[:,0];y=x[:,1:].sum(1);print(name,'count, repeat in >=8 of 15, all 15, never again, any sign of AP change in same direction in >=8',sum(w),sum(w&(y>=8)),sum(w&(y==15)),sum(w&(y==0)),sum(w&(((D[:,1:]*(1 if name=='won' else -1))>0).sum(1)>=8)))
  v=w&(y>=8); print('>=8 classes, mean AP delta over other 15, count delta',len(set(c[v])),round(D[v,1:].mean(),3),round((V[v,1:]-U[v,1:]).mean(),3))
  if k==20:
   print('same side: changes to sketch alone / photo alone; number where all three still cross')
   for j in (0,1):
    r=[i for i,n in enumerate(modes) if i and n.split(':')[j]=='short'];assert len(r)==3;print([str(modes[i]) for i in r],sum(w&x[:,r].all(1)))
  assert np.all(y<=15)
print('paired AP delta by prompt',D.mean(0).round(3));print('marginal hit change by prompt',(V-U).mean(0).round(3))
assert lost.shape==(14179,16) and not (lost&won).any()
# cluster check, post hoc only. Average the 16 paired contrasts within sketch.
W=np.column_stack([D.mean(1),((V<20).astype(float)-(U<20)).mean(1)*100,((V==0).astype(float)-(U==0)).mean(1)*100, (V-U).mean(1)])
Y=np.stack([W[c==i].sum(0) for i in C]); N=np.array([(c==i).sum() for i in C]); draw=np.random.default_rng(42).integers(0,len(C),size=(10000,len(C))); sample=Y[draw].sum(1)/N[draw].sum(1)[:,None];loo=(Y.sum(0)-Y)/(N.sum()-N[:,None]); assert np.allclose(Y.sum(0)/N.sum(),W.mean(0))
print('z-Z mean over prompts: delta AP points, delta <20pp, delta zero pp, delta hits; query-weighted, fixed gallery. Rows: point; class bootstrap 2.5/97.5%; leave one class out min/max.');print(np.vstack([W.mean(0),np.percentile(sample,[2.5,97.5],axis=0),loo.min(0),loo.max(0)]).round(4))
