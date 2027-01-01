"""Return to the row norms by constrained rotations, preserving first/second moments."""
from ce_moments import *

def match_norms(p,a,O):
    device=p.device
    p,a,O=p.cpu(),a.cpu(),O.cpu()
    n,k,_=p.shape
    f=t.stack([t.ones_like(a),a],2).double()
    u=t.linalg.qr(f).Q
    eye=t.eye(k,dtype=t.float64,device=p.device)[None]
    H=eye-u@u.mT
    G=p.double()@p.double().mT
    target=G.diagonal(dim1=1,dim2=2)
    for iteration in range(40):
        B=O@G@O.mT
        residual=target-B.diagonal(dim1=1,dim2=2)
        if residual.abs().amax().item()<1e-7:break
        HB=H@B
        # d diag(B) = 2 diag(KB), where K is skew and K=HKH.
        JJ=2*(H*(B@HB)-HB*HB.mT)
        # Sum of squared norms is fixed. The null direction is the constant.
        d=t.linalg.solve(JJ+1/k+1e-9*eye,residual.unsqueeze(-1))
        K=H@((d-d.mT)*B)@H
        K=(K-K.mT)*.5
        O=t.linalg.solve(eye-.5*K,(eye+.5*K)@O)
    else:
        raise ArithmeticError(('row norms failed',float(residual.abs().amax())))
    return (O.float()@p).to(device),O.to(device),iteration

def run_pilot(j):
    V,m=loadce(j)
    g=t.Generator(device='cuda').manual_seed(42)
    x=V[::max(1,len(V)//128)][:128].cuda()
    f=x[:,:1];p=x[:,1:];a=(p*f).sum(2)
    z,O=mix(p,a,t.randn(len(p),47,47,device=p.device,dtype=t.float64,generator=g))
    r,U,it=match_norms(p,a,O)
    print(j,it,'min geometry',float((r*p).sum(2).mean()),'norm',float((r.norm(dim=2)-p.norm(dim=2)).abs().max()),
          'align',float(((r*f).sum(2)-a).abs().max()),'orth',float((U.mT@U-t.eye(49,device=U.device)).abs().max()),flush=True)

if __name__=='__main__':
    init()
    for j in '12':run_pilot(j)
    print('DONE')
