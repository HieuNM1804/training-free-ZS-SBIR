"""Exclude the target class from every pairwise direction. Diagnostic only."""
from .role_pairbound_report import observations,W,np

def directions(a):
    def sign(x):
        v=x.sum(0);return np.where(abs(v)>1e-12*abs(x).sum(0),np.sign(v),0.)
    # Direct exclusion avoids losing tiny values to cancellation.
    return np.stack([sign(a[np.arange(len(a))!=k]) for k in range(len(a))])

def report():
    for tag,D,A,n,raw in observations():
        w=W[W@n>0];den=w@n;print(tag)
        def score(label,b):
            value=100*(w@b)/den
            print(label,np.round(np.r_[value[0],np.quantile(value[1:],[.025,.975]),100*b.sum()/A.sum()],5),sum(b>0))
        fitted=D@np.sign(D.sum(0));L=directions(D)
        hold=(D*L).sum(1);supported=(abs(D)*(L!=0)).sum(1)
        assert np.isclose(fitted.sum(),abs(D.sum(0)).sum())
        assert (abs(hold)<=supported+1e-12).all() and (supported<=A+1e-12).all()
        score('upper',A);score('fixed',fitted);score('excluded',hold)
        score('fixed minus excluded',fitted-hold);score('nonzero reference',supported)
        if raw is not None:score('equal-weight reference',(D*directions(raw)).sum(1))
        else:print('share of supported',round(100*hold.sum()/supported.sum(),5))

if __name__=='__main__':report()
