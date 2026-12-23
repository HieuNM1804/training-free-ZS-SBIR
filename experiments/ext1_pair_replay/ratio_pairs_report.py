from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'ratio_pairs-plan.md')=='668af260ec6d40fc2cb2ed37c5955c5f81f7b84bed85d3a4cc27a4fee181c737'
r=np.load(d/'euclid.npz');a=np.load(d/'cross_reader.npz');z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
assert r['old']==sha(d/'cross_reader.npz') and sha(d/'euclid.npz')=='214c9534fa9bdcd044caffefa191bbe0ae8ff0d3131a19e89b56f8b1cad9f446'
y=z['class_id'];s=z['source_id'];i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T
b=np.load(d/'blank_path.npz')['blank'];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
assert (s[i]==s[j]).all() and len(set(zip(np.minimum(i,j),np.maximum(i,j))))==len(i)==35852 and (i!=j).all()
t=np.load(d/'native_shift.npz');k=r['ratio']*np.stack([t['native_S_len'],t['fixed_S_len']],axis=1)
print('centroid norm control',np.max(abs(k[i]-k[j])));assert np.max(abs(k[i]-k[j]))<1e-6
for h in [i!=j,b[i]==b[j]]:
    l=i[h];u=j[h];cid=y[l];_,g=np.unique(s[l],return_inverse=True);q=1/np.bincount(g)[g];den=np.bincount(cid,weights=q)
    print('pairs/sources',len(l),len(np.unique(g)))
    def delta(x,sg):
        n=np.bincount(cid,weights=q*sg*(x[l]-x[u]));lo,hi=np.quantile((w@n)/(w@den),[.025,.975]);return '%.4f [%.4f, %.4f] %d'%(n.sum()/den.sum(),lo,hi,(n>0).sum())
    for nm in ('FF','NF','FN','NN'):
        v=(nm[0]=='F')*1;other='NF'[1-v]+nm[1]
        raw,c=[a[nm+'_'+t].astype(float)*100 for t in ('base','S')]
        pen=c-raw
        for m in ('Euclidean','spread'):
            def ratio(k,j):
                z=a[k+'_spread'];return r['ratio'][:,j] if m=='Euclidean' else z[0]/z[1]
            def side(x):return np.sign(x[l]-x[u])
            sg=side(ratio(nm,v));opp=side(ratio(other,1-v))
            print(nm,m,'raw/S/L/top10/cross',*(delta(t,sg) for t in (raw[:,0],c[:,0],pen[:,0],pen[:,3])),delta(pen[:,0],opp))
