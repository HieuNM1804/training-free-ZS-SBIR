"""Separate first-positive AP credit and the breadth of rank changes against FP."""
from report import *

def breadth(z,bs):
    n=z['joint'].sum((1,2,3))
    relevant=np.rint((17100-np.sqrt(17100**2-4*n))/2).astype(int)
    assert np.all(relevant*(17100-relevant)==n)
    first,up,down=np.moveaxis(z['tail'][:,:,6:9].astype(np.int64),2,0)
    assert (first>0).all() and np.all(up+down<=relevant[:,None])
    assert not (up[:,1].any() or down[:,1].any())
    first_ap=100/(relevant[:,None]*first)
    ap=100*z['ap_all'].astype(float)
    diff={}
    for i,j in [(1,0),(6,1),(2,0),(3,2),(4,2),(1,3),(1,4),(7,1),(8,1),(9,8),(11,10),(13,12),(15,14),(1,4)]:
        d=ap[:,i]-ap[:,j]
        t=first_ap[:,i]-first_ap[:,j]
        same=(first[:,i]==first[:,j])
        o=diff[MODES[i]+'-'+MODES[j]]=dict(first_rank_up=(first[:,i]<first[:,j]).sum(),first_rank_down=(first[:,i]>first[:,j]).sum(),first_rank_tied=same.sum(),improved_when_first_fixed=((d>0)&same).sum(),first_only=bs.ci(bs.total(t)),other_positives=bs.ci(bs.total(d-t)))
        if 1 in [i,j]:
            u,v=(up[:,i],down[:,i]) if j==1 else (down[:,j],up[:,j])
            o.update(all_positives=relevant.sum(),moved_up=u.sum(),moved_down=v.sum(),more_up_than_down=(u>v).sum(),at_least_two_up=(u>=2).sum(),majority_up=(2*u>relevant).sum(),fraction_up=bs.ci(bs.total(u/relevant)),fraction_down=bs.ci(bs.total(v/relevant)))
    write('breadth.json',diff)
    return diff
if __name__=='__main__':
    meta,z=load()
    print(breadth(z,Bootstrap(z['class_ids']))['Proj-FP'])
