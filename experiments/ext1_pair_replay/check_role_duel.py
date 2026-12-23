"""Grid quadrature of a finite inversion law including an AP=1 row."""
from .role_b1duel import t,draw,attribute


def test():
    t.set_num_threads(1)
    # The three positive ranks are 1, 3, 6, so a draw uses rank 3 with 2/5
    # and rank 6 with 3/5. Their respective numbers of negatives are 1 and 3.
    lab = t.tensor([0,1,0,1,1,0])
    orders = t.tensor([[0,1,2,3,4,5],[0,2,5,1,3,4]])
    fold = t.tensor([0,1,2,3,-1,-1])
    src = t.tensor([0,0])
    grids = [(t.arange(n,dtype=t.double)+.5)/n for n in (5,3,12)]
    u = t.cartesian_prod(*grids).T[:,None,:].expand(-1,2,-1)
    a,b,f,m = draw(orders,lab,0,src,fold,u)
    assert m[1]==0 and abs(m[0]-5/18)<1.e-12
    for i,j,w in [(2,1,.4),(5,1,.2),(5,3,.2),(5,4,.2)]:
        options = {0,1,2,3}-{0,int(fold[i]),int(fold[j])}
        for h in range(4):
            event = (a[0]==i)&(b[0]==j)&(f[0]==h)
            expected = w/len(options) if h in options else 0
            assert abs(float(event.double().mean())-expected)<1.e-12
    prob = t.tensor([[.5,.25,.25]],dtype=t.double).expand(6,-1)
    delta = t.tensor([[1,-1,0],[0,-2,0],[1,-1,-2],[0,-2,-2],
                      [.75,-1.25,-.5],[0,0,-1]],dtype=t.double)
    v,e = attribute(prob,delta,t.zeros(6,dtype=t.long),t.ones(6,dtype=t.long))
    assert v[:5,:5].eq(t.eye(5,dtype=t.bool)).all() and v[2,5] and v[5,6]
    assert e<1.e-12
    print('Inversion probabilities, fold exclusions, AP=1 and all five sign cases OK')


if __name__=='__main__':
    test()
