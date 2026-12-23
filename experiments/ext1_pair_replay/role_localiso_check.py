from .role_blocaliso import np,t,project

def run():
    t.set_num_threads(1);t.manual_seed(42)
    for n in (2,3,7,23,601,32875):
        p=t.randn(6,n,dtype=t.double).softmax(1);a=t.randn_like(p)
        for u in (p,-p,a):
            z=project(p,u);y=project(p,u,True);i=p.argsort(1,descending=True)
            assert t.allclose(project(z,z),z) and t.allclose(z.sum(1),p.sum(1))
            if u is p:assert t.allclose(p,z)
            if u is not a:assert t.allclose(y,z)
            if n<1000:
                for j in range(len(p)):
                    w=u[j,i[j]];ix=np.split(i[j].numpy(),1+np.flatnonzero(np.diff(w.numpy())<=0))
                    for k in ix:assert t.allclose(z[j,k],p[j,k].mean())
    print('projection checks passed')
if __name__=='__main__':run()
