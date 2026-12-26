"""P209 diagnostic on completed KD orders only. No retrieval code here."""
from itertools import product,permutations,combinations
from pathlib import Path
import json,hashlib
import numpy as np
P=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/'four-lock.md')=='30088333f975262583d5018ae192431b06446d15e85050423e4ddcfecce1e67f'
# 0000 and 1111 have identical columns. Include one to conserve total mass.
bits=list(product([0,1],repeat=4))[:-1]
axes=list(permutations(range(4),2))
T=np.array([[b[i]*(1-b[j]) for b in bits]for i,j in axes]+[[1]*15],np.int64)
I=[0,1,2,3,4,5,7,8,9,12];A=T[I];assert np.linalg.matrix_rank(A)==np.linalg.matrix_rank(T)==10
target=[bits.index(tuple(int(x)for x in p))for p in ['1010','0101','1100','0011']]
C=np.eye(15,dtype=np.int64)[target]

def vertices():
    # Enumerate a basis for every vertex of the LP dual, with integer checks.
    V=[set()for i in C];scale=60
    for idx in combinations(range(15),10):
        B=A[:,idx].T;det=round(np.linalg.det(B))
        if not det:continue
        assert scale%abs(det)==0
        inv=np.rint(np.linalg.inv(B)*scale).astype(np.int64)
        assert np.array_equal(B@inv,scale*np.eye(10))
        Y=C[:,idx]@inv.T
        for j in np.flatnonzero((Y@A<=scale*C).all(1)):V[j].add(tuple(Y[j]))
    return [np.array(sorted(v))for v in V],scale

def solve(F):
    assert F.dtype==np.int64 and F.min()>=0
    a=F[:,I];assert np.allclose(a@np.linalg.lstsq(A.T,T.T,rcond=None)[0],F,rtol=0,atol=1e-5)
    V,s=vertices();L=np.array([(a@v.T).max(1) for v in V]).T
    # Exact LP lower bounds rounded up for integer counts.
    assert L.min()>=0
    return (L+s-1)//s

def identify(F):
    def d(i,j):return F[:,axes.index((i,j))]+F[:,axes.index((j,i))]
    base=d(0,3)+d(1,2)
    r=base-d(0,2)-d(1,3);q=base-d(0,1)-d(2,3)
    assert not np.any(r%2) and not np.any(q%2)
    return r//2,q//2

def test():
    from scipy.optimize import linprog
    rng=np.random.default_rng(42)
    x=np.vstack([np.eye(15,dtype=np.int64),rng.integers(0,5000,(250,15)),rng.integers(0,2,(100,15))*rng.integers(0,300000,(100,15))]);F=x@T.T
    r,d=identify(F);X=x[:,[5+1,9]].sum(1)
    assert np.array_equal(r,x[:,target[:2]].sum(1)-X) and np.array_equal(d,x[:,target[2:]].sum(1)-X)
    L=solve(F);assert np.all(L<=x[:,target]) and np.array_equal(L[:15],x[:15,target])
    for obs,lower in zip(F,L):
        for v,z in zip(C,lower):
            result=linprog(v,A_eq=T,b_eq=obs,method='highs')
            assert result.success and int(np.ceil(result.fun-1e-6))==z
    print('validated',len(x),'patterns /',len(x)*4,'LPs')

def collect(path,labels):
    v=read(path/'validation.json');assert v['baseline_exact'] and v['N']==14179
    F=[];Y=[];names=[];R=[]
    for g in v['shards']:
        files=sorted((path/'segments'/str(g['shard'])).glob('*.npz'))
        assert len(files)==len(g['segments'])==71 and g['exit']==0
        for f,h in zip(files,g['segments']):
            m=read(f.with_suffix('.json'));assert sha(f)==m['sha']==h
            ix=[m['modes'].index(a) for a in labels]
            assert m['pair_fields'][:2]==['fixed','broken']
            def get(x,i,j):
                a,b=ix[i],ix[j];pr=m['pairs']
                return x[:,pr.index([a,b]),0] if [a,b] in pr else x[:,pr.index([b,a]),1]
            with np.load(f,allow_pickle=False)as z:
                Y.extend(z['class_ids']);names.extend(z['sketches']);w=z['path_data']
                R.extend(np.median(w[:,7,:,3]/(w[:,5,:,0]-w[:,7,:,4]),axis=1))
                x=z['pair_changes'];F.append(np.column_stack([get(x,i,j) for i,j in axes]))
    assert len(names)==len(set(names))==14179
    y=np.asarray(Y);R=np.asarray(R);c=np.rint([np.median(R[y==i])for i in range(25)]).astype(np.int64)
    assert c.sum()==17100 and np.max(abs(c[y]-R))<1e-5
    mat=np.column_stack((np.concatenate(F),c[y]*(17100-c[y]))).astype(np.int64)
    return mat,y

def assess(F,y):
    r,d=identify(F);L=solve(F)
    losses=F[:,axes.index((0,3))];gains=F[:,axes.index((3,0))]
    assert (L[:,[0,2]].sum(1)<=losses).all() and (L[:,[1,3]].sum(1)<=gains).all()
    W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
    def stat(x,n,s):
        a,b=[np.bincount(y,weights=v)for v in (x,n)];assert min(b)>0
        return dict(count=int(a.sum()),denom=int(b.sum()),fraction=a.sum()/b.sum(),ci95=np.quantile((W@a)/(W@b),[.025,.975]).tolist(),above=int(sum(a>s*b)),byclass=(a/b).tolist())
    D=stat(r-d,np.ones(len(y)),0);a,b,c,e=[stat(L[:,j],n,.5) for j,n in enumerate([losses,gains,losses,gains])]
    return dict(exact_diff=D,r_loss=a,r_gain=b,d_loss=c,d_gain=e,H1=D['ci95'][0]>0 and D['above']>=17,H2=a['ci95'][0]>.5 and a['above']>=17)

def main():
    f=P/'decision.json';v=read(f);assert max(v['maximum_absolute_error_P203'].values())==0
    F,y=collect(P,['Best202','RadiusQ','DirectionQ','SwapQ'])
    ans=assess(F,y);ans.update(lock=sha(P/'four-lock.md'),script=sha(Path(__file__)),validation=sha(P/'validation.json'))
    b=(json.dumps(ans,indent=2,allow_nan=False)+'\n').encode();g=P/'four-result.json'
    if g.exists():assert g.read_bytes()==b
    else:g.write_bytes(b)
    print(ans['H1'],ans['H2'],ans['exact_diff']['count'],ans['r_loss']['fraction'])
if __name__=='__main__':
    import sys
    if '--test' in sys.argv:
        test()
        F,y=collect(P.parent/'P206',['CLIP','FP','Psham','Best202'])
        z=assess(F,y);x=read(P.parent/'P206/paired.json')['Best202-CLIP']['transitions']
        assert z['r_loss']['denom']==x['broken'] and z['r_gain']['denom']==x['fixed']
        assert z['d_loss']['denom']==x['broken'] and z['d_gain']['denom']==x['fixed']
        print('directed changes validated on P206',x['broken'],x['fixed'])
    else:main()
