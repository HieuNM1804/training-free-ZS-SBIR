"""Three rankings, exact bounds from directional transition counts, post-score only."""
import numpy as np, hashlib,json
from pathlib import Path
D=Path('ket-qua/anh-anh');d=D/'P205';r=D/'P229'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def interval(am,mb,ab,hit=None):
    u,v=am;w,z=mb;f,h=ab
    # x=001. Then 011=f-x,101=w-x,010=u-f+x,110=z-u+f-x,100=h-110.
    np.testing.assert_array_equal(u-v+w-z,f-h)
    low=np.maximum.reduce([0*f,f-u,w-v])
    high=np.minimum.reduce([f,w,z-u+f])
    if hit is not None:
        size,A=hit
        low=np.maximum(low,h+w-A)
        high=np.minimum(high,size-A-u)
    assert (high>=low).all()
    return low,high,z-u+f-high,z-u+f-low,u+w-f

def test():
    from itertools import product
    bits=np.array(list(product([0,1],repeat=3))).T
    # Enumerate all eight pattern counts in [0,2]. Compare with the predictions.
    x=np.array(list(product(range(3),repeat=8)))
    def edges(i,j):return np.stack([x@((1-bits[a])*bits[b]) for a,b in [(i,j),(j,i)]])
    am,mb,ab=edges(0,1),edges(1,2),edges(0,2)
    for hit in [None,(x.sum(1),x@bits[0])]:
        l,h,a,b,j=interval(am,mb,ab,hit)
        assert ((l<=x[:,1])&(h>=x[:,1])&(a<=x[:,6])&(b>=x[:,6])).all()
        np.testing.assert_array_equal(x[:,2]+x[:,5],j)
        for t in [l,h]:
            u,v=am;w,z=mb;f,g=ab;N=x.sum(1)
            b6=z-u+f-t;cs=[t,u-f+t,f-t,g-b6,w-t,b6]
            rest=N-sum(cs);ones=0*rest if hit is None else hit[1]-g-w+t
            assert np.min([rest-ones,*cs,ones])>=0
            assert (np.stack([rest-ones,*cs,ones],1).sum(1)==N).all()
    print('6561 histograms both endpoints feasible')
test()

v=read(d/'validation.json');assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
keys=('sketches','class_ids','hits200','pair_changes','ap_all','ap1001_end','ap1_100','ap101_200','ap201_1000')
rows=[];meta=None
for g in v['shards']:
    files=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
    assert len(files)==len(g['segments'])==71 and g['exit']==0
    for f,h in zip(files,g['segments']):
        m=read(f.with_suffix('.json'));assert sha(f)==m['sha']==h and m['gallery_sha']==v['gallery']
        if meta is None:meta=m
        assert all(meta[a]==m[a] for a in ['modes','pairs','pair_fields'])
        with np.load(f) as q:rows.append({a:q[a] for a in keys})
z={a:np.concatenate([u[a] for u in rows]) for a in keys}
y=z['class_ids'];n=np.bincount(y);assert len(n)==25 and len(set(z['sketches']))==len(y)==14179
assert m['pair_fields'][:2]==['fixed','broken'] and m['pair_fields'][4:6]==['entered200','left200']
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
K=m['modes'];P=m['pairs'];ap=z['ap_all'].astype(float)*100;deep=z['ap1001_end'].astype(float)*100
assert abs(ap-100*sum(z[a].astype(float) for a in keys[-4:])).max()<4.e-5
cnt=lambda x:np.bincount(y,weights=x)
def diff(i,j,cut):
    rev=[j,i] not in P
    a=P.index([i,j] if rev else [j,i]);val=z['pair_changes'][:,a,cut:cut+2].astype(np.int64)
    t=val[:,::-1].T if rev else val.T
    if cut==4:np.testing.assert_array_equal(t[0]-t[1],z['hits200'][:,j].astype(int)-z['hits200'][:,i])
    return t

def stat(num,den):
    a,b=cnt(num),cnt(den);assert b.min()>0
    return np.r_[a.sum()/b.sum(),(W@a)/(W@b),a/b]

def info(t,threshold):
    l,h=np.quantile(t[1:10001],[.025,.975]);up=int((t[10001:]>threshold).sum())
    return dict(mean=t[0],ci=[l,h],up=up,passed=bool(l>threshold and up>=17))
rat=[]
for f in sorted((d/'segments').glob('*/*.npz')):
    with np.load(f)as t:
        a=t['path_data'];rat.append(np.median(a[:,7,:,3]/(a[:,5,:,0]-a[:,7,:,4]),axis=1))
raw=np.concatenate(rat);R=np.rint([np.median(raw[y==j])for j in range(25)]).astype('i8');assert R.sum()==17100 and abs(raw-R[y]).max()<1e-5
ctr={};out=dict(validation=sha(d/'validation.json'),N=len(y),modes={})
for mode in ['R','U']:
    for label,a,middle,b in [('order','L','Shape','FP'),('scale','Shape','Space','FP'),('space','Shape','Scale','FP')]:
        i,j,k=[K.index(mode+s) for s in (a,middle,b)];name=mode+label
        entry=out['modes'][name]=dict(path=[K[t]for t in (i,j,k)],ap=ap[:,[i,j,k]].mean(0).tolist(),deep=deep[:,[i,j,k]].mean(0).tolist())
        for cut,tag in [(0,'kd'),(4,'top')]:
            ab=diff(i,k,cut);hit=(R[y],z['hits200'][:,i].astype('i8')) if cut else None
            l,h,a1,b1,back=interval(diff(i,j,cut),diff(j,k,cut),ab,hit)
            part=entry[tag]=dict(roundtrip=int(back.sum()))
            for sub,lo,hi,den in [('fix',l,h,ab[0]),('harm',a1,b1,ab[1])]:
                x=stat(lo,den);bnd=stat(hi,den);ctr[name,tag,sub]=(x,bnd)
                part[sub]=dict(n=int(den.sum()),lower=info(x,.5),upper=info(bnd,.5))
            print(name,tag,[round(part['fix'][a]['mean']*100,2)for a in ('lower','upper')],part['fix']['lower']['up'],part['roundtrip'])
x=ctr['Rorder','kd','fix'];u=ctr['Uorder','kd','fix'];out['R_U']=[info(x[i]-u[1-i],0)for i in range(2)]
out['verdict']=dict(H1=info(x[0],.5)['passed'],H2=info(ctr['Rscale','kd','fix'][0],.5)['passed'],H3=out['R_U'][0]['passed'])

def lp_test():
    from scipy.optimize import linprog
    from itertools import product
    b=np.array(list(product([0,1],repeat=3))).T
    samples=np.random.default_rng(42).choice(len(y),size=8,replace=False)
    M=np.array([np.ones(8),*((1-b[a])*b[h] for a,h in [(0,1),(1,0),(1,2),(2,1),(0,2),(2,0)])])
    for a in out['modes'].values():
        i,j,k=map(K.index,a['path']);a['steps']=[]
        for l,t in [(i,j),(j,k),(i,k)]:
            u=dict(ap=info(stat(ap[:,t]-ap[:,l],np.ones(len(y))),0),deep=info(stat(deep[:,t]-deep[:,l],np.ones(len(y))),0),pairs=diff(l,t,0).sum(1).tolist(),top=diff(l,t,4).sum(1).tolist());a['steps'].append(u)
        for cut in (0,4):
            e=[diff(l,h,cut) for l,h in [(i,j),(j,k),(i,k)]]
            sol=interval(*e,hit=(R[y],z['hits200'][:,i]) if cut else None)
            X=np.vstack((M,b[0])) if cut else M
            for v in samples:
                total=R[y[v]] if cut else R[y[v]]*(17100-R[y[v]])
                rhs=np.r_[total,np.concatenate([q[:,v] for q in e])]
                if cut:rhs=np.r_[rhs,z['hits200'][v,i]]
                for col,(idx,sign) in enumerate([(1,1),(1,-1),(6,1),(6,-1)]):
                    fit=linprog(np.eye(8)[idx]*sign,A_eq=X,b_eq=rhs)
                    assert fit.success and abs(sign*fit.fun-sol[col][v])<1e-6
    print('384 independent LP endpoint checks OK')
lp_test()
print(out['verdict'],out['R_U']);(r/'decision.json').write_bytes((json.dumps(out,allow_nan=False,indent=2)+'\n').encode())
