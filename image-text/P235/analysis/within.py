from matched import ix,g,Q,P,F
from paired import *
# Compare different sketches of a single source only in post-hoc analysis.
def within(f):
    def compare(u1,u0):
        u1=u1&g;u0=u0&g
        c=lambda m:np.bincount(u,weights=m);n1=c(u1);n0=c(u0);common=(n1>0)&(n0>0)
        lab=y[np.unique(u,return_index=True)[1]][common];k=np.unique(lab).size
        W1=W(k)
        def test(x):
            t=c(u1*x)[common]/n1[common]-c(u0*x)[common]/n0[common]
            _,ind=np.unique(lab,return_inverse=True);q=W1@np.bincount(ind,weights=t)/(W1@np.bincount(ind))
            return np.round([t.mean(),*np.quantile(q,[.025,.975]),(t>0).mean()],4).tolist()
        return dict(sources=int(common.sum()),classes=k,hit_n=int((common[u]&u1).sum()),miss_n=int((common[u]&u0).sum()),ap={name:test(f[name][:,0]) for name in ['CLIP','Route','FP','DotR','CosR']})
    return dict(same_source=compare(Q,~Q),source_named=compare(Q&P,~Q&P),source_missed=compare(Q&~P,~Q&~P))
if __name__=='__main__':
    from pull236 import status
    print(status()[-275:]);print(within(dict(d,CosR=d['Unit'])));print([p.name for p in R.glob('paired*')]);
    with tarfile.open(R/'visual236b.tgz') as t:
        s=t.extractfile('experiments/one_sketch/paths.py').read().decode();print(s[s.index('def encode'):s.index('def encode')+980]);print(s[s.index('def banks'):s.index('def banks')+810]);print(s[s.index('    def without(y'):s.index('    def without(y')+370]);
