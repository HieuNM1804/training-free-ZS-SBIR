"""Post-hoc overlap beyond marginal failure rates at fixed sketch and Z band."""
from class86 import validate
import numpy as np

def excess(j):
    t=j.astype('d')
    n=t.sum((-1,-2));a=t[...,0,:].sum(-1);b=t[...,:,0].sum(-1)
    expected=np.divide(a*b,n,out=np.zeros_like(n),where=n>0)
    return np.stack((t[...,0,0],expected,b,n),-1)

def audit(z):
    j=z['joint'];y=z['class_ids'];s=excess(j)
    draws=np.random.default_rng(42).multinomial(25,[.04]*25,10000)
    print('strict CLIP loss | strict Z loss, percent, incl CLIP ties in denominator')
    for name,x in zip(['1-200','201-1000','1001-end','after200','all'],[*s.transpose(1,0,2),s[:,1:].sum(1),s.sum(1)]):
        m=np.stack([x[y==i].sum(0) for i in range(25)])
        def rate(rows):
            obs,exp,den,_=rows.T
            assert np.all(den>0)
            return np.stack([obs,exp,obs-exp],-1)*100/den[:,None]
        print(name,'observed, marginal-null, excess',rate(m.sum(0,keepdims=True))[0].round(5),'95%',np.quantile(rate(draws@m)[:,2],[.025,.975]).round(5),'positive classes',sum(rate(m)[:,2]>0))
if __name__=='__main__':audit(validate())
