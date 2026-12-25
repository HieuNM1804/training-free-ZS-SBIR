"""Post-score flip overlap bounds on each query. All orders include KD ties."""
from report import load,Bootstrap,np,write
m,z=load();bs=Bootstrap(z['class_ids'])
def stat(x,den=None):return bs.ci(bs.total(x),None if den is None else bs.total(den))
def pair(k,b):return z['pair_changes'][:,m['pairs'].index([k,b])].T
res={}
for ix,name in [(0,'pair'),(4,'top200')]:
    # A positive-negative order or a positive's top-200 membership is binary.
    f,h=pair(7,5)[ix:ix+2];g,j=pair(8,5)[ix:ix+2];a,b=pair(8,7)[ix:ix+2]
    same=f+j-b
    np.testing.assert_array_equal(same,g+h-a)
    # shared fixes + shared breaks = total shared changes
    lo=np.maximum(0,same-np.minimum(h,j));hi=np.minimum(same,np.minimum(f,g))
    assert (lo<=hi).all() and (lo>=0).all()
    np.testing.assert_array_equal(f-h-g+j,b-a)
    res[name]=dict(totals=[int(u.sum()) for u in [f,h,g,j,same,lo,hi]],
        fixed_K_minus_V=stat(f-g),harm_V_minus_K=stat(j-h),net=stat(b-a),
        fix_lo_fraction_K=stat(lo*100,f),fix_hi_fraction_K=stat(hi*100,f),
        fix_hi_overlap=stat(100*hi,f+g-hi),fix_min_K_unique=stat(100*(f-hi),f),
        harm_difference_fraction=stat(100*(j-h),j))
write('result.json',res);print(res)
