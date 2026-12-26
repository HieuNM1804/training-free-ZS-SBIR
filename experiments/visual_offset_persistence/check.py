"""P220. Bounds from matched pairwise transition counts. Evaluator only."""
from pathlib import Path
from itertools import product,combinations
from functools import lru_cache
import sys,hashlib,json
import numpy as np
D=Path('ket-qua/anh-anh');P=D/'P220'
rd=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
bits=np.asarray(list(product([0,1],repeat=4)),np.int64)
target=['1010','1110','0010','0110','0101','0001','1101','1001']
C=np.eye(16,dtype=np.int64)[[int(k,2)for k in target]]
C=np.vstack((C,-C))

def constraints(pairs,hit):
    M=[np.ones(16,np.int64)]
    for i,j in pairs:M.extend([bits[:,i]*(1-bits[:,j]),bits[:,j]*(1-bits[:,i])])
    if hit:M.extend(bits.T)
    return np.asarray(M)

@lru_cache(None)
def vertices(pairs,hit):
    # Select independent rows, then enumerate feasible basic solutions of
    # the dual. Verify basis, row span and inequalities with integer arithmetic.
    M=constraints(pairs,hit);keep=[]
    for j in range(len(M)):
        if np.linalg.matrix_rank(M[keep+[j]])>len(keep):keep.append(j)
    A=M[keep];k=len(keep);fac=120;V=[set()for _ in C];first=True
    for ix in combinations(range(16),k):
        H=A[:,ix].T;det=round(np.linalg.det(H))
        if det==0:continue
        assert fac%abs(det)==0
        inv=np.rint(np.linalg.inv(H)*fac).astype(np.int64)
        assert np.array_equal(H@inv,fac*np.eye(k,dtype=np.int64))
        if first:
            trans=M[:,ix]@inv.T;assert np.array_equal(trans@A,M*fac);first=False
        Y=C[:,ix]@inv.T
        for j in np.flatnonzero((Y@A<=fac*C).all(axis=1)):V[j].add(tuple(Y[j]))
    assert all(V)
    return keep,trans,[np.asarray(sorted(x))for x in V],fac

def solve(F,pairs,hit):
    keep,R,V,s=vertices(pairs,hit);A=F[:,keep];assert np.array_equal(A@R.T,F*s)
    L=np.column_stack([(A@v.T).max(1) for v in V]);L=(L+s-1)//s
    lo,hi=L[:,:8],-L[:,8:]
    assert (lo>=0).all() and (hi>=lo).all()
    return lo,hi

def load(t,names):
    d=D/t;val=rd(d/'validation.json');assert val['baseline_exact'] and val['N']==14179
    assert sha(d/'visual.tgz')==val['bundle']
    Y=[];Q=[];R=[];Z=[];H=[];F=[];A=[];pairs=None
    for g in val['shards']:
        files=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
        assert len(files)==len(g['segments'])==71 and g['exit']==0
        for f,h in zip(files,g['segments']):
            m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h and m['gallery_sha']==val['gallery']
            ix=[m['modes'].index(k)for k in names];pr=m['pairs'];pf=m['pair_fields']
            assert [pf[u]for u in (0,1,4,5)]==['fixed','broken','entered200','left200']
            cols=[];edges=[]
            for i,j in combinations(range(4),2):
                a,b=ix[i],ix[j]
                if [a,b]in pr:cols.append((pr.index([a,b]),0))
                elif [b,a]in pr:cols.append((pr.index([b,a]),1))
                else:continue
                edges.append((i,j))
            if pairs is None:pairs=tuple(edges)
            assert pairs==tuple(edges) and (2,3)in pairs
            with np.load(f,allow_pickle=False)as z:
                Q.extend(z['sketches']);Y.extend(z['class_ids']);w=z['path_data']
                R.extend(np.median(w[:,7,:,3]/(w[:,5,:,0]-w[:,7,:,4]),axis=1))
                x=z['pair_changes'];H.append(z['hits200'][:,ix]);A.append(z['ap_all'][:,ix]);
                def trans(offset):return np.column_stack([x[:,k,offset+(rev^side)]for k,rev in cols for side in (0,1)])
                F.append(trans(0));Z.append(trans(4))
    y=np.asarray(Y);R=np.asarray(R);r=np.rint([np.median(R[y==j])for j in range(25)]).astype(np.int64)
    assert r.sum()==17100 and abs(r[y]-R).max()<1e-5 and len(Q)==len(set(Q))==14179
    h=np.concatenate(H);n=r[y];f=np.column_stack([n*(17100-n),np.concatenate(F)]);z=np.column_stack([n,np.concatenate(Z),h]);
    for a,(i,j)in enumerate(pairs):np.testing.assert_array_equal(z[:,1+2*a]-z[:,2+2*a],h[:,i].astype(int)-h[:,j])
    return y,Q,val['gallery'],pairs,f.astype(np.int64),z.astype(np.int64),np.concatenate(A).mean(0)*100

def tests(pairs,hit):
    from scipy.optimize import linprog
    M=constraints(pairs,hit);rng=np.random.default_rng(42)
    X=np.vstack((np.eye(16,dtype=np.int64),rng.integers(0,50000,(24,16))))
    F=X@M.T;L,U=solve(F,pairs,hit);Z=X@C[:8].T
    assert (L<=Z).all() and (Z<=U).all()
    for row,i in enumerate(rng.choice(len(X),6,replace=False)):
        for j,a in enumerate(C):
            v=linprog(a,A_eq=M,b_eq=F[i]);assert v.success
            assert np.ceil(v.fun-1e-6)==(L[i,j]if j<8 else -U[i,j-8])

def analyze(t,names):
    y,Q,g,pairs,f,z,ap=load(t,names)
    out=dict(source=sha(D/t/'validation.json'),pairs=pairs,ap=ap.tolist(),modes=names)
    for hit,name,F in [(False,'pairs_kd',f),(True,'top',z)]:
        if '--test'in sys.argv:tests(pairs,hit)
        lo,hi=solve(F,pairs,hit);ix=1+2*pairs.index((2,3));b=F[:,ix:ix+2]
        assert (lo.reshape(-1,2,4).sum(2)<=b).all() and (hi.reshape(-1,2,4).sum(2)>=b).all()
        W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
        def count(x):return np.bincount(y,weights=x).astype(np.int64)
        stats={}
        for j,k in enumerate(target):
            a=np.stack([count(lo[:,j]),count(hi[:,j])]);n=count(b[:,j//4]);assert n.min()>0
            v=a.sum(1)/n.sum();bs=(W@a.T)/(W@n)[:,None];cl=a/n
            ci=np.quantile(bs,[.025,.975],axis=0).T
            stats[k]=dict(N=int(n.sum()),counts=a.sum(1).tolist(),fraction=v.tolist(),ci=ci.tolist(),classes=(cl>.5).sum(1).tolist(),passed=bool(ci[0,0]>.5 and (cl[0]>.5).sum()>=17),byclass=a.tolist(),denom=n.tolist())
        out[name]=stats
    return y,Q,g,out

def diff(a,b):
    W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
    def val(z,i):
        n=np.asarray(z['denom']);x=np.asarray(z['byclass'][i]);return x.sum()/n.sum(),(W@x)/(W@n),x/n
    out=[]
    for i in range(2):
        x,u,r=val(a,i);y,v,s=val(b,1-i);ci=np.quantile(u-v,[.025,.975]);n=int(((r-s)>.15).sum());out.append(dict(mean=x-y,ci=ci.tolist(),above=n,passed=bool(ci[0]>.15 and n>=17)))
    return out

def main():
    jobs={'native':('P207',['NativeOff','NativePOff','NativeQOff','CLIP']),'text':('P207',['TextOff','TextPOff','TextQOff','TextNative']),'FP':('P205',['RFP','RL','PL','BothL'])}
    extra='--transfer' in sys.argv
    if extra:
        assert (D/'P210/decision.json').is_file()
        for name in ['DD','PP','PD']:jobs[name]=('P210',[name+k for k in ['00','10','01','11']])
    result=dict(plan=sha(P/'plan.md'),code=sha(Path(__file__)))
    for k,(t,names) in jobs.items():
        y,Q,g,ans=analyze(t,names)
        if k=='native':y0,q0,g0=y,Q,g
        assert Q==q0 and g==g0;np.testing.assert_array_equal(y,y0)
        print(k,ans['pairs'],ans['ap']);result[k]=ans
        for tag in ['pairs_kd','top']:
            for j in ['1010','1110','0101','0001']:
                x=ans[tag][j];print(tag,j,x['N'],x['counts'],np.round(x['fraction'],5),np.round(x['ci'][0],5),x['classes'],x['passed'])
            if k!='native':
                a=diff(ans[tag]['1110'],result['native'][tag]['1110']);ans['excess_'+tag]=a;print(tag,'excess',a)
    path=P/('templates.json' if extra else 'decision.json');b=(json.dumps(result,indent=1,allow_nan=False)+'\n').encode()
    if path.exists():assert path.read_bytes()==b
    else:path.write_bytes(b)
if __name__=='__main__':main()
