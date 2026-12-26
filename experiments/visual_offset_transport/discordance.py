"""Post hoc analysis of pair inversions and AP in the identical gallery."""
from report import load,Bootstrap,write,np

def audit():
    m,z=load();bs=Bootstrap(z['class_ids']);i=m['pairs'].index([18,17]);assert m['modes'][17:19]==['Best201','Best202']
    a,b=z['pair_changes'][:,i,:2].astype(np.int64).T
    dp=100*(z['ap_all'][:,18].astype(float)-z['ap_all'][:,17]);n=z['joint'].sum((1,2,3))
    R=np.rint((17100-np.sqrt(17100**2-4*n))/2).astype(int)
    assert np.all(R*(17100-R)==n)
    h=z['hits200'][:,18].astype(float)-z['hits200'][:,17]
    k=(a-b)/n*100
    out={'accuracy_pp':bs.ci(bs.total(k)),'mean_rank_change':bs.ci(bs.total((b-a)/R))}
    for side,sign in [('more_fixed',a>b),('more_broken',b>a),('tie',a==b)]:
        out[side]=dict(n=sign.sum(),up=((dp>0)&sign).sum(),down=((dp<0)&sign).sum(),ap_credit=(dp*sign).mean(),
            pairs=int((a[sign]-b[sign]).sum()),hits_net=int(h[sign].sum()))
    assert sum(out[t]['pairs']for t in ('more_fixed','more_broken','tie'))==int(a.sum()-b.sum())
    write('triage.json',out);return out
if __name__=='__main__':audit()
