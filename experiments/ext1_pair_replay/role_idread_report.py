"""Within-class repeatability of the four interventions at fixed vocabulary."""
from .role_b1spectrum_report import read,decompose,d,np,W

def components(X,s,g):
    ids,ix,n=np.unique(s,return_inverse=True,return_counts=True);n=n[:,None]
    sums=np.zeros((len(ids),X.shape[1]));sq=np.zeros_like(sums)
    np.add.at(sums,ix,X);np.add.at(sq,ix,X**2)
    sub=(n[:,0]>1);y=g[ids[sub]];m=(sums/n)[sub]
    same=((sums[sub]**2-sq[sub])/(n[sub]*(n[sub]-1)))
    selfprod=(sq/n)[sub];assert len(y)==2499
    A=[];B=[]
    for j in range(25):
        t=y==j;h=m[t];l=len(h);cross=(h.sum(0)**2-(h*h).sum(0))/(l*(l-1))
        A.append(same[t].mean(0)-cross);B.append(selfprod[t].mean(0)-cross)
    A,B=map(np.array,(A,B));assert (B>0).all() and (A<=B+1.e-10).all()
    return (W@A)/(W@B),A/B

def main():
    f=np.load(d/'role_b1spectrum.npz');s=f['src'];g=f['g'];r=np.load(d/'native_support.npz')
    assert np.array_equal(r['s'],s) and np.array_equal(r['g'],g)
    q=read('role_b1spectrum',0)[1];p=read('role_b1spectrum_w',1)[1]
    table=np.concatenate([q,p],1).astype(float);v,j=decompose(table.reshape(2,2,2,2,-1))
    X=np.vstack([v,j[0,1],table[3,3]-table[0,0],table[0,0],table[3,3],r['N'][:,0]]).T
    print('effects/AP x100',np.round(X.mean(0)*100,5))
    v=X[:,5];assert len(v)==14179
    for name,mask in [('gain',v>0),('loss',v<0),('tie',v==0)]:
        print(name,sum(mask),'contribution',round(100*v[mask].sum()/len(v),6))
    print('delta in points p10,50,90',np.round(np.quantile(v,[.1,.5,.9])*100,5))
    print('at least 10 points up and down',sum(v>=.1),sum(v<=-.1))
    sg=g[s];count=np.bincount(sg);print('positive classes',sum(np.bincount(sg,v)>0))
    part=np.bincount(sg,weights=1.*(v>0));print('gain percent CI',np.round(np.quantile(100*(W[1:]@part)/(W[1:]@count),[.025,.975]),5))
    R,C=components(X,s,g)
    for key,w,c in zip(['q order','q levels','g order','g levels','q order x g levels','change','B','W','N','g levels minus q order'],[*R.T,R[:,3]-R[:,0]],[*C.T,C[:,3]-C[:,0]]):
        print(key,np.round(100*np.r_[w[0],np.quantile(w[1:],[.025,.975])],5),sum(c>0))
    fixed,_=components((s%29).astype(float)[:,None],s,g);np.testing.assert_allclose(fixed,1.,atol=1e-10)
if __name__=='__main__':main()
