"""Post-KD aggregate deconvolution. No rank generation and no inference."""
import hashlib,json,itertools,sys
from pathlib import Path
import numpy as np
BASE=Path('ket-qua/anh-anh')
DEST=BASE/'P118'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())

def bounds(f,g,h,i,d,n,wl,wh):
    # A has f fixes and g breaks, B has h fixes and i breaks, d disagreements.
    twice=f+g+h+i-d
    assert np.all(twice%2==0)
    common=twice//2
    union=d+common
    lo=np.maximum.reduce([0*common,common-np.minimum(g,i),f+h-wh])
    hi=np.minimum.reduce([common,np.minimum(f,h),n-wl-g-i+common])
    assert np.all((wl<=wh)&(lo<=hi)&(union<=n)&(common>=0)&(common<=union))
    return common,union,lo,hi,common-hi,common-lo

def test():
    from collections import defaultdict
    same=defaultdict(list)
    for bits in itertools.product(range(8),repeat=4):
        u,a,b=((np.array(bits)>>j)&1 for j in range(3))
        row=((a>u).sum(),(a<u).sum(),(b>u).sum(),(b<u).sum(),(a!=b).sum(),len(u))
        w=(u==0).sum();x=((a>u)&(b>u)).sum();y=((a<u)&(b<u)).sum()
        for wl in range(w+1):
            for wh in range(w,5):same[row+(wl,wh)].append((x,y))
    for key,z in same.items():
        c,v,lo,hi,s,t=bounds(*key);a,b=zip(*z)
        assert (min(a),max(a),min(b),max(b))==(lo,hi,s,t)
        assert all(x+y==c for x,y in z)
    print('four-item exhaustive binary histories',len(same))

def load(name):
    root=BASE/name
    v=read(root/'validation.json');assert v['N']==14179 and v['baseline_exact'] and sha(root/'visual.tgz')==v['bundle']
    parts=[];flags=[]
    for i,proof in enumerate(v['shards']):
        files=sorted((root/'segments'/str(i)).glob('*.npz'))
        assert len(files)==len(proof['segments'])==71
        for p,h in zip(files,proof['segments']):
            m=read(p.with_suffix('.json'));assert sha(p)==h==m['sha']
            flags.append((m['modes'],m['pairs']))
            with np.load(p) as a:parts.append({k:a[k] for k in ['ap_all','class_ids','joint','pair_changes','path_data','sketches']})
    assert all(f==flags[0] for f in flags)
    z={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    assert len(set(z['sketches']))==len(z['ap_all'])==14179
    return *flags[0],z

def run(name):
    modes,pairs,z=load(name);y=z['class_ids'];N=len(y)
    assert modes[1]=='FP' and N==14179
    mat=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
    def ci(x,w=None):
        n=np.bincount(y,weights=x);d=np.bincount(y,weights=w)
        assert d.min()>0
        dif=(n.sum()-n)/(d.sum()-d)
        return dict(mean=float(n.sum()/d.sum()),ci=np.percentile((mat@n)/(mat@d),[2.5,97.5]).tolist(),loo=[float(dif.min()),float(dif.max())])
    def counts(u,v):
        if [u,v] in pairs:return z['pair_changes'][:,pairs.index([u,v]),:2].T.astype(np.int64)
        return z['pair_changes'][:,pairs.index([v,u]),:2].T[::-1].astype(np.int64)
    j=z['joint'].sum((1,3));wl=j[:,0];wh=wl+j[:,1];n=j.sum(1)
    a=6;f,g=counts(a,1);result={}
    for mode in (['Psham','P00','Q01','Qproj','B01'] if name=='P115' else ['Mean','Linear','Angle','Norm']):
        b=modes.index(mode);h,i=counts(b,1);p,q=counts(a,b)
        np.testing.assert_array_equal(f-g-h+i,p-q)
        c,v,lo,hi,blo,bhi=bounds(f,g,h,i,p+q,n,wl,wh)
        ap=z['ap_all'].astype(float)*100
        o=result[mode]=dict(a=modes[a],b=mode,intersection=int(c.sum()),union=int(v.sum()),jaccard=ci(c,v),fix_lower=ci(lo,f+h-lo),fix_upper=ci(hi,f+h-hi),break_lower=ci(blo,g+i-blo),break_upper=ci(bhi,g+i-bhi),joint_fixes=[int(lo.sum()),int(hi.sum())],joint_breaks=[int(blo.sum()),int(bhi.sum())],absolute=ci(abs(ap[:,a]-ap[:,b])),change=ci(ap[:,a]-ap[:,b]),opposite=ci(((ap[:,a]-ap[:,1])*(ap[:,b]-ap[:,1])<0).astype(float)))
        for l,k in enumerate(['FP','CLIP']):
            t=z['path_data'][:,l];u=t[:,a]-t[:,b]
            for scale,index in [('raw',1),('standard',5)]:o[k+'_'+scale]=ci(u[:,index]-u[:,index+1],t[:,1,0])
        print(mode,o['jaccard'],o['fix_lower']['mean'],o['fix_upper']['mean'],o['opposite']['mean'])
    out=DEST/(name+'.json');raw=json.dumps(result,indent=2,allow_nan=False).encode()
    if out.exists():assert out.read_bytes()==raw
    else:out.write_bytes(raw)
if __name__=='__main__':
    test();run(sys.argv[1])
