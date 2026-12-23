from .role_gaprun_report import read,np

def report():
    y,B,W,Z,_=read()
    ids=np.unique(y);g=((ids[:,None]==y)*1.)
    n=g.sum(1);assert np.all(n>0) and len(n)==25
    h=np.random.default_rng(42).integers(25,size=(5000,25))
    def estimate(x,mode,odds):
        totals=g@x
        if mode=='micro':
            u=totals.sum(0)/n.sum();v=totals[h].sum(1)/n[h].sum(1)[:,None]
        else:
            per=totals/n[:,None];u=per.mean(0);v=per[h].mean(1)
        t=np.vstack((u,v));assert (t>0).all()
        if odds:t=t/(1-t)
        return t[:,0]/t[:,1]
    for label,i in [('k',5),('prob',11),('first-failure odds',7)]:
        data=[x[:,i:i+2] if i==5 else 1-x[:,i:i+2] for x in (B,W,Z)]
        for mode in ('micro','macro'):
            b,w,z=[estimate(x,mode,i==7) for x in data]
            print(label,mode,'B W Z',np.round([b[0],w[0],z[0]],6))
            for name,v in [('W-B',w-b),('Z-B',z-b)]:
                print(name,np.round([v[0],*np.quantile(v[1:],[.025,.975])],6))
    for x in (B,W,Z):np.testing.assert_allclose((g@x[:,5:7])/(g@(1-x[:,11:13])), (g@x[:,5:7])[:,0:1]/(g@(1-x[:,11:13]))[:,0:1]+np.zeros((25,2)),rtol=1e-6)
if __name__=='__main__':report()
